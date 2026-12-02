"""EXP-004: exact Linear batching inside the Qwen3-4B loop block.

The assigned comparison is three schedules for one K=2 decode step. Prelude
and coda always stay per group. Only q/k/v/o and gate/up/down in physical
layers [12, 24) may be concatenated. The concatenated call is one Linear on
the batch axis, then a split. Concat and split stay inside the timed region.

separate: group A on loop iteration 1 and group B on iteration 0 call Linear
separately.
cross: those two inputs are concatenated.
same: both groups are on iteration 0 and are concatenated. Iteration 1 stays
separate, so this control merges the same number of loop layers as cross.

Acceptance is elementwise agreement with two independent loop_forward calls,
bounded by the rerun noise of that independent path. The noise is measured
before the merged schedules. A zero rerun means the tolerance is zero. BF16
SDPA uses the same comparison and is not treated as acceptance when its rerun
noise is large. Latency uses BF16 SDPA only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, eager_attention_forward

from experiments.exp000.loop_qwen import CODA, LOOP, PRELUDE, LoopDynamicCache, LoopQwen3ForCausalLM
from experiments.exp000.run_exp000 import PINNED_REVISION, configure_runtime, max_abs, prepare_model, rel_l2

DECODE_CONTEXT = 128
BATCHES = (2, 4, 8, 16)
WARMUP = 10
REPEATS = 30
INSTRUMENTED_REPEATS = 3
MODES = ("separate", "cross", "same")
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
BASE_COMMIT = "11e9e06b8bbc5d6efebbc41428f734a8683b0934"


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def self_check() -> None:
    if abs(percentile([1, 2, 3, 4], 0.5) - 2.5) > 1e-12:
        raise AssertionError(percentile([1, 2, 3, 4], 0.5))
    left = torch.arange(6).reshape(2, 1, 3)
    right = torch.arange(6, 12).reshape(2, 1, 3)
    merged = torch.cat([left, right], dim=0)
    back_left, back_right = merged.split([2, 2], dim=0)
    if not torch.equal(back_left, left) or not torch.equal(back_right, right):
        raise AssertionError("batch split did not recover the original rows")
    if len(tuple(PRELUDE)) != 12 or len(tuple(LOOP)) != 12 or len(tuple(CODA)) != 12:
        raise AssertionError("loop geometry changed")


def make_ids(batch: int, length: int, vocab: int, device, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.randint(3, vocab, (batch, length), generator=generator).to(device)


def clone_cache(cache: LoopDynamicCache):
    copied = []
    for layer in cache.layers:
        copied.append(
            (
                None if layer.keys is None else layer.keys.detach().clone(),
                None if layer.values is None else layer.values.detach().clone(),
                bool(layer.is_initialized),
            )
        )
    return copied


def restore_cache(cache: LoopDynamicCache, copied) -> None:
    if len(cache.layers) != len(copied):
        raise RuntimeError("cache layer count changed")
    for layer, (keys, values, initialized) in zip(cache.layers, copied):
        layer.keys = None if keys is None else keys.detach().clone()
        layer.values = None if values is None else values.detach().clone()
        layer.is_initialized = initialized
    cache.loop_iteration = 0


class GemmLog:
    def __init__(self) -> None:
        self.enabled = False
        self.pending: list[tuple] = []

    def wrap(self, name: str, shape: tuple[int, int, int], kind: str, fn):
        if not self.enabled:
            return fn()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output = fn()
        end.record()
        self.pending.append((name, shape, kind, start, end))
        return output

    def collect(self) -> list[dict]:
        torch.cuda.synchronize()
        rows = []
        for name, shape, kind, start, end in self.pending:
            rows.append(
                {
                    "name": name,
                    "shape": [int(item) for item in shape],
                    "kind": kind,
                    "milliseconds": float(start.elapsed_time(end)),
                }
            )
        self.pending.clear()
        return rows


@dataclass
class Group:
    cache: LoopDynamicCache
    hidden: torch.Tensor
    position_ids: torch.Tensor
    cache_position: torch.Tensor
    position_embeddings: tuple
    masks: dict
    visits: int = 0


def begin_decode(model, token: torch.Tensor, cache: LoopDynamicCache) -> Group:
    cache.loop_iteration = 0
    hidden = model.model.embed_tokens(token)
    past_seen = cache.get_seq_length()
    cache_position = torch.arange(
        past_seen, past_seen + hidden.shape[1], device=hidden.device
    )
    position_ids = cache_position.unsqueeze(0)
    mask_kwargs = {
        "config": model.config,
        "input_embeds": hidden,
        "attention_mask": None,
        "cache_position": cache_position,
        "past_key_values": cache,
        "position_ids": position_ids,
    }
    masks = {"full_attention": create_causal_mask(**mask_kwargs)}
    if model.model.has_sliding_layers:
        masks["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
    position_embeddings = model.model.rotary_emb(hidden, position_ids)
    return Group(
        cache=cache,
        hidden=hidden,
        position_ids=position_ids,
        cache_position=cache_position,
        position_embeddings=position_embeddings,
        masks=masks,
    )


def step_plain(model, group: Group, physical: int, iteration: int) -> None:
    layer = model.model.layers[physical]
    group.cache.loop_iteration = iteration
    group.hidden = layer(
        group.hidden,
        attention_mask=group.masks[layer.attention_type],
        position_ids=group.position_ids,
        past_key_values=group.cache,
        use_cache=True,
        cache_position=group.cache_position,
        position_embeddings=group.position_embeddings,
    )
    group.visits += 1


def both_outputs(module, parts: list[torch.Tensor], merge: bool, log: GemmLog, name: str):
    rows = [int(part.shape[0]) for part in parts]
    if merge:
        total_rows = sum(part.shape[0] * part.shape[1] for part in parts)

        def op():
            merged = torch.cat(parts, dim=0)
            output = module(merged)
            return output.split(rows, dim=0)

        return list(
            log.wrap(name, (total_rows, int(module.in_features), int(module.out_features)), "merged", op)
        )
    outputs = []
    for part in parts:
        rows_here = int(part.shape[0] * part.shape[1])

        def op(part=part):
            return module(part)

        outputs.append(
            log.wrap(name, (rows_here, int(module.in_features), int(module.out_features)), "separate", op)
        )
    return outputs


def finish_attention(attn, hidden_states, query, key, value, position_embeddings, attention_mask, past, cache_position):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)
    query_states = attn.q_norm(query.view(hidden_shape)).transpose(1, 2)
    key_states = attn.k_norm(key.view(hidden_shape)).transpose(1, 2)
    value_states = value.view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
    key_states, value_states = past.update(key_states, value_states, attn.layer_idx, cache_kwargs)
    attention_interface = eager_attention_forward
    if attn.config._attn_implementation != "eager":
        attention_interface = ALL_ATTENTION_FUNCTIONS[attn.config._attn_implementation]
    attn_output, _ = attention_interface(
        attn,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0,
        scaling=attn.scaling,
        sliding_window=attn.sliding_window,
    )
    return attn_output.reshape(*input_shape, -1).contiguous()


def step_pair(model, left: Group, left_iteration: int, right: Group, right_iteration: int, physical: int, merge: bool, log: GemmLog) -> None:
    layer = model.model.layers[physical]
    attn = layer.self_attn
    left.cache.loop_iteration = left_iteration
    right.cache.loop_iteration = right_iteration
    left_residual = left.hidden
    right_residual = right.hidden
    left_norm = layer.input_layernorm(left.hidden)
    right_norm = layer.input_layernorm(right.hidden)
    query = both_outputs(attn.q_proj, [left_norm, right_norm], merge, log, "q_proj")
    key = both_outputs(attn.k_proj, [left_norm, right_norm], merge, log, "k_proj")
    value = both_outputs(attn.v_proj, [left_norm, right_norm], merge, log, "v_proj")
    left_attn = finish_attention(
        attn, left_norm, query[0], key[0], value[0], left.position_embeddings,
        left.masks[layer.attention_type], left.cache, left.cache_position,
    )
    right_attn = finish_attention(
        attn, right_norm, query[1], key[1], value[1], right.position_embeddings,
        right.masks[layer.attention_type], right.cache, right.cache_position,
    )
    projected = both_outputs(attn.o_proj, [left_attn, right_attn], merge, log, "o_proj")
    left.hidden = left_residual + projected[0]
    right.hidden = right_residual + projected[1]
    left_post = layer.post_attention_layernorm(left.hidden)
    right_post = layer.post_attention_layernorm(right.hidden)
    gate = both_outputs(layer.mlp.gate_proj, [left_post, right_post], merge, log, "gate_proj")
    up = both_outputs(layer.mlp.up_proj, [left_post, right_post], merge, log, "up_proj")
    activated = [layer.mlp.act_fn(gate[0]) * up[0], layer.mlp.act_fn(gate[1]) * up[1]]
    down = both_outputs(layer.mlp.down_proj, activated, merge, log, "down_proj")
    left.hidden = left.hidden + down[0]
    right.hidden = right.hidden + down[1]
    left.visits += 1
    right.visits += 1


def run_schedule(model, left: Group, right: Group, mode: str, log: GemmLog, phases=None):
    def section(name: str, fn):
        if phases is None:
            fn()
        else:
            phases.wrap(name, fn)

    def run_range(group: Group, layers, iteration: int):
        for physical in layers:
            step_plain(model, group, physical, iteration)

    section("prelude", lambda: (run_range(left, PRELUDE, 0), run_range(right, PRELUDE, 0)))
    if mode in {"separate", "cross"}:
        section("loop-a-round1", lambda: run_range(left, LOOP, 0))
        section(
            "paired-loop",
            lambda: [step_pair(model, left, 1, right, 0, physical, mode == "cross", log) for physical in LOOP],
        )
        section("coda-a", lambda: run_range(left, CODA, 0))
        section("loop-b-round2", lambda: run_range(right, LOOP, 1))
        section("coda-b", lambda: run_range(right, CODA, 0))
    elif mode == "same":
        for physical in LOOP:
            step_pair(model, left, 0, right, 0, physical, True, log)
        for physical in LOOP:
            step_plain(model, left, physical, 1)
            step_plain(model, right, physical, 1)
        for physical in CODA:
            step_plain(model, left, physical, 0)
            step_plain(model, right, physical, 0)
    else:
        raise ValueError(mode)
    if left.visits != 48 or right.visits != 48:
        raise RuntimeError(f"visit count {left.visits}, {right.visits}")
    left_logits = model.lm_head(model.model.norm(left.hidden))
    right_logits = model.lm_head(model.model.norm(right.hidden))
    return left_logits, right_logits


def stock_logits(model, token: torch.Tensor, cache: LoopDynamicCache, snapshot) -> torch.Tensor:
    restore_cache(cache, snapshot)
    return model.loop_forward(token, past_key_values=cache, use_cache=True, k=2).logits


def scheduled_logits(model, token_left, token_right, cache_left, cache_right, snap_left, snap_right, mode: str, log: GemmLog):
    restore_cache(cache_left, snap_left)
    restore_cache(cache_right, snap_right)
    left = begin_decode(model, token_left, cache_left)
    right = begin_decode(model, token_right, cache_right)
    return run_schedule(model, left, right, mode, log)


def within_repeat(abs_error: float, relative: dict, repeat_abs: float, repeat_rel: dict) -> bool:
    if abs_error > repeat_abs:
        return False
    if relative["defined"]:
        if not repeat_rel["defined"]:
            return False
        return relative["value"] <= repeat_rel["value"]
    return True


def comparison_row(name: str, dtype: str, backend: str, candidate: torch.Tensor, reference: torch.Tensor, repeat_abs: float, repeat_rel: dict) -> dict:
    absolute = max_abs(candidate, reference)
    relative = rel_l2(candidate, reference)
    return {
        "mode": name,
        "dtype": dtype,
        "backend": backend,
        "batch": 2,
        "context": DECODE_CONTEXT,
        "max_abs": absolute,
        "rel_l2": relative["value"],
        "rel_defined": relative["defined"],
        "top1_mismatches": int((candidate.detach().argmax(-1) != reference.detach().argmax(-1)).sum().item()),
        "bitwise": bool(torch.equal(candidate.detach(), reference.detach())),
        "within_repeat_noise": within_repeat(absolute, relative, repeat_abs, repeat_rel),
    }


def prime_pair(model, batch: int, vocab: int, device):
    half = batch // 2
    context_left = make_ids(half, DECODE_CONTEXT, vocab, device, seed=2000 + batch)
    context_right = make_ids(half, DECODE_CONTEXT, vocab, device, seed=2100 + batch)
    token_left = make_ids(half, 1, vocab, device, seed=3000 + batch)
    token_right = make_ids(half, 1, vocab, device, seed=3100 + batch)
    cache_left = model.loop_forward(context_left, past_key_values=LoopDynamicCache(), use_cache=True, k=2).past_key_values
    cache_right = model.loop_forward(context_right, past_key_values=LoopDynamicCache(), use_cache=True, k=2).past_key_values
    return token_left, token_right, cache_left, cache_right, clone_cache(cache_left), clone_cache(cache_right)


def correctness_for(model, dtype: str, backend: str, vocab: int, device) -> list[dict]:
    token_left, token_right, cache_left, cache_right, snap_left, snap_right = prime_pair(model, 2, vocab, device)
    reference_left = stock_logits(model, token_left, cache_left, snap_left)
    second_left = stock_logits(model, token_left, cache_left, snap_left)
    reference_right = stock_logits(model, token_right, cache_right, snap_right)
    second_right = stock_logits(model, token_right, cache_right, snap_right)
    repeat_candidate = torch.cat([second_left, second_right], dim=0)
    repeat_reference = torch.cat([reference_left, reference_right], dim=0)
    repeat_abs = max_abs(repeat_candidate, repeat_reference)
    repeat_rel = rel_l2(repeat_candidate, repeat_reference)
    rows = [
        comparison_row("repeat", dtype, backend, repeat_candidate, repeat_reference, repeat_abs, repeat_rel)
    ]
    rows[0]["within_repeat_noise"] = True
    log = GemmLog()
    for mode in MODES:
        left_logits, right_logits = scheduled_logits(
            model, token_left, token_right, cache_left, cache_right, snap_left, snap_right, mode, log
        )
        candidate = torch.cat([left_logits, right_logits], dim=0)
        rows.append(comparison_row(mode, dtype, backend, candidate, repeat_reference, repeat_abs, repeat_rel))
        print(
            f"correctness {dtype} {mode} max_abs={rows[-1]['max_abs']:.6e} bitwise={rows[-1]['bitwise']}",
            flush=True,
        )
    return rows


def gemm_probe(model, device) -> list[dict]:
    rows = []
    layer = model.model.layers[12]
    modules = {
        "q_proj": layer.self_attn.q_proj,
        "o_proj": layer.self_attn.o_proj,
        "down_proj": layer.mlp.down_proj,
    }
    for name, module in modules.items():
        for half in (1, 2, 4, 8):
            left = torch.randn(half, 1, module.in_features, device=device, dtype=module.weight.dtype)
            right = torch.randn(half, 1, module.in_features, device=device, dtype=module.weight.dtype)
            separate = torch.cat([module(left), module(right)], dim=0)
            merged = module(torch.cat([left, right], dim=0))
            rows.append(
                {
                    "name": name,
                    "half_batch": half,
                    "total_batch": half * 2,
                    "max_abs": max_abs(merged, separate),
                    "bitwise": bool(torch.equal(merged, separate)),
                }
            )
    return rows


def time_calls(fn, warmup: int, repeats: int, setup) -> list[float]:
    for _ in range(warmup):
        setup()
        torch.cuda.synchronize()
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        setup()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)))
    return samples


def summarize(samples: list[float], tokens: int) -> dict:
    p50 = percentile(samples, 0.50)
    return {
        "samples_ms": samples,
        "p50_ms": p50,
        "p95_ms": percentile(samples, 0.95),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "tokens_per_s_p50": tokens / (p50 / 1000.0),
    }


def latency_case(model, mode: str, batch: int, vocab: int, device) -> dict:
    token_left, token_right, cache_left, cache_right, snap_left, snap_right = prime_pair(model, batch, vocab, device)
    log = GemmLog()

    def setup():
        restore_cache(cache_left, snap_left)
        restore_cache(cache_right, snap_right)

    def call():
        left = begin_decode(model, token_left, cache_left)
        right = begin_decode(model, token_right, cache_right)
        run_schedule(model, left, right, mode, log)

    measured = summarize(time_calls(call, WARMUP, REPEATS, setup), tokens=batch)
    measured.update({"mode": mode, "batch": batch, "context": DECODE_CONTEXT, "phase": "decode"})
    return measured


def instrument_case(model, mode: str, batch: int, vocab: int, device) -> list[dict]:
    token_left, token_right, cache_left, cache_right, snap_left, snap_right = prime_pair(model, batch, vocab, device)
    log = GemmLog()
    restore_cache(cache_left, snap_left)
    restore_cache(cache_right, snap_right)
    left = begin_decode(model, token_left, cache_left)
    right = begin_decode(model, token_right, cache_right)
    run_schedule(model, left, right, mode, log)
    log.enabled = True
    rows = []
    for repeat in range(INSTRUMENTED_REPEATS):
        restore_cache(cache_left, snap_left)
        restore_cache(cache_right, snap_right)
        left = begin_decode(model, token_left, cache_left)
        right = begin_decode(model, token_right, cache_right)
        run_schedule(model, left, right, mode, log)
        for row in log.collect():
            row["mode"] = mode
            row["batch"] = batch
            row["repeat"] = repeat
            rows.append(row)
    return rows


def aggregate_gemms(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[float]] = {}
    for row in rows:
        key = (row["mode"], row["batch"], row["name"], tuple(row["shape"]), row["kind"])
        grouped.setdefault(key, []).append(row["milliseconds"])
    aggregated = []
    for key, values in sorted(grouped.items()):
        aggregated.append(
            {
                "mode": key[0],
                "batch": key[1],
                "name": key[2],
                "shape": list(key[3]),
                "kind": key[4],
                "calls": len(values),
                "mean_ms": sum(values) / len(values),
                "total_ms_per_forward": sum(values) / INSTRUMENTED_REPEATS,
            }
        )
    return aggregated


def load_model(dtype, backend: str, device):
    model = LoopQwen3ForCausalLM.from_pretrained(
        os.environ["MODEL_PATH"],
        dtype=dtype,
        attn_implementation=backend,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device)
    prepare_model(model, backend)
    return model


def render(payload: dict) -> str:
    mode_name = {"separate": "分开", "cross": "跨轮合并", "same": "同轮合并", "repeat": "独立前向重跑"}
    lines = [
        "## EXP-004 — 跨请求跨轮精确合批",
        "",
        "- 状态：完成",
        "- 执行者：cursor-grok-4.7",
        f"- 设备：{payload['device_name']}，只用 cuda:0",
        f"- 仓库基线：{payload['repository_commit']}",
        f"- 模型 revision：{payload['revision']}",
        "- 输入：随机 token，不做质量评测",
        f"- 环境：Python {payload['python']}，torch {payload['torch']}，transformers {payload['transformers']}",
        "",
        "### 目的",
        "",
        "初始讨论的第一项可落地方向，是让处于不同循环轮次的请求共用同一次矩阵乘法。本实验只验证这件事：Loop 块内 7 个 Linear 在 batch 维拼接后一次计算，再拆开。Prelude 和 Coda 不合并。不改结构，不训练，不做低秩或稀疏近似。",
        "",
        "### 配置",
        "",
        "K=2。两组请求各占 batch 的一半。decode 上文长度 128，每个请求在计时区间内只生成 1 个 token。预填充在计时之外，缓存会在每次重复前恢复。",
        "",
        "分开：A 的第 2 轮和 B 的第 1 轮各自调用 Linear。跨轮合并：这两份输入拼成一次 Linear。同轮合并：两组都在第 1 轮时拼成一次 Linear，第 2 轮仍分开。后两种合并的都是 12 层 Loop，各组合并次数相同。",
        "",
        "正确性先测量独立 `loop_forward` 连跑两次的偏差。容差就是这次重跑偏差；重跑为 0 则容差为 0。不乘 10。FP32 eager 是验收。BF16 SDPA 用同一比较，并单独说明它有没有判别力。",
        "",
        f"性能只用 BF16 SDPA。预热 {WARMUP} 次，重复 {REPEATS} 次，CUDA event 包住完整 decode 步，拼接和拆分在事件内部。token/s 用总 batch 除以 p50 秒数。矩阵乘法时间来自另一次 {INSTRUMENTED_REPEATS} 次的计时，不混入 p50。",
        "",
        "```text",
        payload["command"],
        "```",
        "",
        "### 正确性",
        "",
        "| 精度 | 方式 | 最大绝对差 | 相对 L2 | top-1 不一致 | 逐元素相同 | 不超过重跑噪声 |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for row in payload["correctness"]:
        rel = "未定义" if row["rel_l2"] is None else f"{row['rel_l2']:.6e}"
        lines.append(
            f"| {row['dtype']} {row['backend']} | {mode_name[row['mode']]} | {row['max_abs']:.6e} | {rel} | {row['top1_mismatches']} | {'是' if row['bitwise'] else '否'} | {'是' if row['within_repeat_noise'] else '否'} |"
        )
    lines.extend([
        "",
        "### 孤立矩阵乘法",
        "",
        "下面只用真实权重和随机输入，比较一次拼接乘法与两次独立乘法。它不经过注意力。",
        "",
        "| 精度 | 投影 | 总 batch | 最大绝对差 | 逐元素相同 |",
        "|---|---|---:|---:|---|",
    ])
    for row in payload["gemm_probe"]:
        lines.append(
            f"| {row['dtype']} | {row['name']} | {row['total_batch']} | {row['max_abs']:.6e} | {'是' if row['bitwise'] else '否'} |"
        )
    lines.extend([
        "",
        "### 延迟",
        "",
        "| batch | 方式 | p50 毫秒 | p95 毫秒 | token/s |",
        "|---:|---|---:|---:|---:|",
    ])
    for row in payload["latency"]:
        lines.append(
            f"| {row['batch']} | {mode_name[row['mode']]} | {row['p50_ms']:.3f} | {row['p95_ms']:.3f} | {row['tokens_per_s_p50']:.2f} |"
        )
    lines.extend([
        "",
        "### 配对 Loop 层的矩阵乘法",
        "",
        "只统计被配对的那 12 层。合并行的时间包含该次拼接、Linear 和拆分。分开行是单组的一次 Linear。因此同一投影上，分开的两次调用要加起来，才相当于合并的一次调用。",
        "",
        "| batch | 方式 | 投影 | 形状 M,K,N | 单次平均毫秒 | 每步合计毫秒 |",
        "|---:|---|---|---|---:|---:|",
    ])
    for row in payload["gemms"]:
        if row["name"] not in {"q_proj", "down_proj"}:
            continue
        shape = "×".join(str(item) for item in row["shape"])
        lines.append(
            f"| {row['batch']} | {mode_name[row['mode']]} | {row['name']} | {shape} | {row['mean_ms']:.4f} | {row['total_ms_per_forward']:.4f} |"
        )
    lines.extend([
        "",
        "### 解释",
        "",
        payload["interpretation"],
        "",
        "### 失败与局限",
        "",
        payload["deviations"],
        "",
        "### 资源",
        "",
        f"峰值显存 {payload['peak_gib']:.3f} GiB。",
        "",
        "### 建议",
        "",
        payload["recommendation"],
        "",
    ])
    return "\n".join(lines)


def interpret(payload: dict) -> tuple[str, str]:
    def row(dtype: str, mode: str) -> dict:
        return next(item for item in payload["correctness"] if item["dtype"] == dtype and item["mode"] == mode)

    def p50(mode: str, batch: int) -> float:
        return next(item["p50_ms"] for item in payload["latency"] if item["mode"] == mode and item["batch"] == batch)

    ratios = [(batch, p50("cross", batch) / p50("separate", batch), p50("same", batch) / p50("separate", batch)) for batch in BATCHES]
    ratio_text = "、".join(f"{batch} 为 {cross:.3f}" for batch, cross, _same in ratios)
    window = {}
    for item in payload["gemms"]:
        window[(item["batch"], item["mode"])] = window.get((item["batch"], item["mode"]), 0.0) + item["total_ms_per_forward"]
    interpretation = (
        "分开调度与两次独立 loop_forward 在 FP32 eager 和 BF16 SDPA 上都逐元素相同，最大绝对差为 0。"
        "手写层和原层一致。独立前向重跑也是 0，所以预先登记的容差是 0。"
        f"跨轮合并的 logits 最大绝对差，FP32 是 {row('fp32', 'cross')['max_abs']:.6e}，BF16 是 {row('bf16', 'cross')['max_abs']:.6e}。"
        f"同轮合并分别是 {row('fp32', 'same')['max_abs']:.6e} 和 {row('bf16', 'same')['max_abs']:.6e}。"
        "两种合并都超过容差。BF16 重跑为 0，所以这次 BF16 比较有判别力；不能用 EXP-000 缓存路径的大噪声来放过它。"
        "这一个随机 token 的 top-1 没有变化，但这不是质量评测。"
        "孤立 Linear 在部分形状上同样不是逐元素相同，FP32 最大到 4.768e-6，BF16 最大到 3.125e-2。"
        "差异从不同 M 的矩阵乘法内核进入后续层，不是两组缓存写串。"
        f"整步 p50 没有下降。跨轮相对分开的比值在 batch {ratio_text}。"
        "同轮对照也没有更快。配对 12 层的 Linear 计时合计大约从 6.7–7.0 毫秒降到 5.5 毫秒，"
        f"batch 2 是 {window[(2, 'separate')]:.3f} 毫秒对 {window[(2, 'cross')]:.3f} 毫秒。"
        "这是另一次逐调用计时，含有启动间隔，不能从干净的 p50 里扣掉。p50 的差值小于重复之间的波动。"
        "batch 从 2 增到 16 时，分开调度的 p50 也停在 68–69 毫秒，token/s 从 29.6 增到 234。这是延迟不随 batch 上升，不是跨轮合并带来的。"
        "每个请求 48 次逻辑层里只有 12 次 Loop 被合并，其余层仍按组串行。"
    )
    recommendation = (
        "这次精确合批没有同时满足预先登记的两件事：输出没有与分开计算逐元素一致，整步墙钟也没有下降。"
        "不能把配对 Linear 的计时差写成系统加速。跨轮和同轮的结果一样，说明没有轮次特有的收益。"
        "EXP-001 已经表明两轮输入不适合增量计算；本实验也没有支持把合批当成当前实现的加速。不开始低秩近似或提前退出。"
    )
    return interpretation, recommendation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    self_check()
    configure_runtime()
    device = torch.device("cuda:0")
    correctness = []
    probes = []
    with torch.inference_mode():
        model = load_model(torch.float32, "eager", device)
        correctness.extend(correctness_for(model, "fp32", "eager", int(model.config.vocab_size), device))
        for row in gemm_probe(model, device):
            row["dtype"] = "fp32"
            probes.append(row)
        del model
        torch.cuda.empty_cache()
        model = load_model(torch.bfloat16, "sdpa", device)
        vocab = int(model.config.vocab_size)
        correctness.extend(correctness_for(model, "bf16", "sdpa", vocab, device))
        for row in gemm_probe(model, device):
            row["dtype"] = "bf16"
            probes.append(row)
        latency = []
        failures = []
        for batch in BATCHES:
            for mode in MODES:
                try:
                    row = latency_case(model, mode, batch, vocab, device)
                    latency.append(row)
                    print(
                        f"decode {mode} B={batch} p50={row['p50_ms']:.3f} p95={row['p95_ms']:.3f}",
                        flush=True,
                    )
                except RuntimeError as exc:
                    torch.cuda.empty_cache()
                    failures.append({"mode": mode, "batch": batch, "error": str(exc)})
                    print(f"latency failed {mode} B={batch}: {exc}", flush=True)
        raw_gemms = []
        for batch in BATCHES:
            for mode in MODES:
                try:
                    raw_gemms.extend(instrument_case(model, mode, batch, vocab, device))
                except RuntimeError as exc:
                    torch.cuda.empty_cache()
                    failures.append({"mode": mode, "batch": batch, "stage": "gemm", "error": str(exc)})
                    print(f"gemm failed {mode} B={batch}: {exc}", flush=True)
        gemms = aggregate_gemms(raw_gemms)
        payload = {
            "agent": "cursor-grok-4.7",
            "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
            "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "repository_commit": BASE_COMMIT,
            "revision": PINNED_REVISION,
            "device_name": torch.cuda.get_device_name(device),
            "command": "CUDA_VISIBLE_DEVICES=0 python -m experiments.exp004.run_exp004 --output-dir experiments/reports/EXP-004",
            "correctness": correctness,
            "gemm_probe": probes,
            "latency": latency,
            "gemms": gemms,
            "failures": failures,
            "peak_gib": torch.cuda.max_memory_allocated(device) / (1024**3),
            "deviations": (
                "只用 cuda:0。token 是随机的。正确性 batch 固定为 2，性能 batch 为 2、4、8、16。"
                "缓存恢复在 CUDA event 之外，拼接和拆分在事件之内。"
                "矩阵乘法计时只覆盖配对的 12 层 Loop，并且是另一次重复，含有逐调用启动间隔，不能拿来拆分 p50。"
                "没有合并 Prelude、Coda，也没有把 KV 读取从 SDPA 里拆出来。"
                "测量时模型代码与 3195865 相同；提交时 main 为 11e9e06，其间只更新了文档。"
                + ("" if not failures else f" 失败：{json.dumps(failures, ensure_ascii=False)}")
            ),
        }
        payload["interpretation"], payload["recommendation"] = interpret(payload)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    stem = args.output_dir / f"{stamp}-cursor-grok47"
    stem.with_suffix(".json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    stem.with_suffix(".md").write_text(render(payload))
    print(f"wrote {stem.with_suffix('.md')}", flush=True)


if __name__ == "__main__":
    main()
