"""EXP-003: time the unmodified Qwen3-4B path, the K=1 wrapper, and K=2.

The run only times the model. It does not change the computation or report quality.
End-to-end samples are collected with no module hooks. Module and GEMM times come
from a later instrumented pass and are not mixed into the end-to-end percentiles.

Dense BF16 peak and HBM bandwidth are the A800 80GB PCIe figures in the Lenovo
ThinkSystem product guide: 312 TFLOPS and 1935 GB/s. The sparse 624 TFLOPS figure
is not used. A GEMM is estimated as 2*M*K*N FLOPs and 2*(M*K+K*N+M*N) bytes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache

from experiments.exp000.loop_qwen import LoopDynamicCache, LoopQwen3ForCausalLM, original_forward
from experiments.exp000.run_exp000 import PINNED_REVISION, configure_runtime, prepare_model

PREFILL_LENGTHS = (128, 1024)
DECODE_CONTEXT = 128
DECODE_BATCHES = (1, 4, 8)
WARMUP = 10
REPEATS = 30
INSTRUMENTED_REPEATS = 3
PEAK_BF16_TFLOPS = 312.0
PEAK_BANDWIDTH_GBPS = 1935.0
RIDGE_FLOPS_PER_BYTE = PEAK_BF16_TFLOPS * 1e12 / (PEAK_BANDWIDTH_GBPS * 1e9)
LOOP_START = 12
LOOP_END = 24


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
    flops = 2 * 4 * 8 * 16
    traffic = 2 * (4 * 8 + 8 * 16 + 4 * 16)
    if flops != 1024 or traffic != 448:
        raise AssertionError((flops, traffic))


class GpuSpan:
    def __init__(self) -> None:
        self.region = "other"
        self.stack: list[tuple[str, str, torch.cuda.Event, tuple[int, int, int] | None]] = []
        self.pending: list[tuple[str, str, torch.cuda.Event, torch.cuda.Event, tuple[int, int, int] | None]] = []
        self.visits: dict[int, int] = defaultdict(int)

    def begin(self) -> None:
        self.region = "other"
        self.stack.clear()
        self.pending.clear()
        self.visits.clear()

    def open(self, name: str, shape: tuple[int, int, int] | None = None) -> None:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.stack.append((name, self.region, event, shape))

    def close(self, name: str) -> None:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        opened, region, start, shape = self.stack.pop()
        if opened != name:
            raise RuntimeError(f"closed {name} while {opened} was open")
        self.pending.append((region, name, start, event, shape))

    def collect(self) -> list[dict]:
        torch.cuda.synchronize()
        rows = []
        for region, name, start, end, shape in self.pending:
            rows.append(
                {
                    "region": region,
                    "name": name,
                    "milliseconds": float(start.elapsed_time(end)),
                    "shape": None if shape is None else list(shape),
                }
            )
        self.pending.clear()
        self.stack.clear()
        return rows


def region_for(layer_idx: int, visit: int) -> str:
    if layer_idx < LOOP_START:
        return "prelude"
    if layer_idx >= LOOP_END:
        return "coda"
    return f"loop{visit}"


def install_timers(model, span: GpuSpan) -> tuple[list, object]:
    handles = []

    def pair(module, name: str, shape_of=None, region: str | None = None):
        def pre(mod, args):
            if region is not None:
                span.region = region
            shape = None if shape_of is None else shape_of(mod, args)
            span.open(name, shape)

        def post(mod, args, output):
            span.close(name)

        handles.append(module.register_forward_pre_hook(pre))
        handles.append(module.register_forward_hook(post))

    def linear_shape(mod, args):
        incoming = args[0]
        rows = incoming.shape[0] if incoming.ndim == 2 else incoming.shape[0] * incoming.shape[1]
        return (int(rows), int(mod.in_features), int(mod.out_features))

    pair(model.model.embed_tokens, "embed", region="embed")
    pair(model.model.rotary_emb, "rope", region="rope")
    pair(model.model.norm, "final_norm", region="final_norm")
    pair(model.lm_head, "lm_head", shape_of=linear_shape, region="lm_head")
    for layer_idx, layer in enumerate(model.model.layers):
        def layer_pre(mod, args, layer_idx=layer_idx):
            visit = span.visits[layer_idx]
            span.visits[layer_idx] += 1
            span.region = region_for(layer_idx, visit)
            span.open("decoder")

        def layer_post(mod, args, output):
            span.close("decoder")

        handles.append(layer.register_forward_pre_hook(layer_pre))
        handles.append(layer.register_forward_hook(layer_post))
        pair(layer.input_layernorm, "input_layernorm")
        pair(layer.post_attention_layernorm, "post_attention_layernorm")
        pair(layer.self_attn, "attention")
        pair(layer.self_attn.q_norm, "q_norm")
        pair(layer.self_attn.k_norm, "k_norm")
        pair(layer.mlp, "mlp")
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            pair(getattr(layer.self_attn, name), name, shape_of=linear_shape)
        for name in ("gate_proj", "up_proj", "down_proj"):
            pair(getattr(layer.mlp, name), name, shape_of=linear_shape)

    original_update = DynamicCache.update

    def timed_update(cache, key_states, value_states, layer_idx, cache_kwargs=None):
        span.open("kv_update")
        try:
            return original_update(cache, key_states, value_states, layer_idx, cache_kwargs)
        finally:
            span.close("kv_update")

    DynamicCache.update = timed_update
    return handles, original_update


def remove_timers(handles, original_update) -> None:
    DynamicCache.update = original_update
    for handle in handles:
        handle.remove()


def make_ids(batch: int, length: int, vocab: int, device, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.randint(3, vocab, (batch, length), generator=generator).to(device)


def run_forward(model, mode: str, input_ids: torch.Tensor, cache):
    if mode == "original":
        return original_forward(model, input_ids, past_key_values=cache, use_cache=True)
    k = {"k1": 1, "k2": 2}[mode]
    return model.loop_forward(input_ids, past_key_values=cache, use_cache=True, k=k)


def clone_cache(cache):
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


def restore_cache(cache, copied) -> None:
    if len(cache.layers) != len(copied):
        raise RuntimeError("cache layer count changed")
    for layer, (keys, values, initialized) in zip(cache.layers, copied):
        layer.keys = None if keys is None else keys.detach().clone()
        layer.values = None if values is None else values.detach().clone()
        layer.is_initialized = initialized


def time_calls(fn, warmup: int, repeats: int, setup=None) -> list[float]:
    setup = setup or (lambda: None)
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


def summarize_latency(samples: list[float], tokens: int) -> dict:
    p50 = percentile(samples, 0.50)
    return {
        "samples_ms": samples,
        "p50_ms": p50,
        "p95_ms": percentile(samples, 0.95),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "tokens_per_s_p50": tokens / (p50 / 1000.0),
    }


def prefill_case(model, mode: str, length: int, vocab: int, device) -> dict:
    ids = make_ids(1, length, vocab, device, seed=1000 + length)

    def call():
        run_forward(model, mode, ids, None)

    measured = summarize_latency(time_calls(call, WARMUP, REPEATS), tokens=length)
    measured.update({"mode": mode, "phase": "prefill", "batch": 1, "length": length, "context": 0})
    return measured


def decode_case(model, mode: str, batch: int, vocab: int, device) -> dict:
    context = make_ids(batch, DECODE_CONTEXT, vocab, device, seed=2000 + batch)
    token = make_ids(batch, 1, vocab, device, seed=3000 + batch)
    with torch.inference_mode():
        primed = run_forward(model, mode, context, None)
    snapshot = clone_cache(primed.past_key_values)

    def setup():
        restore_cache(primed.past_key_values, snapshot)

    def call():
        run_forward(model, mode, token, primed.past_key_values)

    measured = summarize_latency(time_calls(call, WARMUP, REPEATS, setup), tokens=batch)
    measured.update(
        {
            "mode": mode,
            "phase": "decode",
            "batch": batch,
            "length": 1,
            "context": DECODE_CONTEXT,
        }
    )
    return measured


def instrument_once(model, span: GpuSpan, mode: str, ids: torch.Tensor, cache) -> list[dict]:
    span.begin()
    with torch.inference_mode():
        run_forward(model, mode, ids, cache)
    rows = span.collect()
    for row in rows:
        row["mode"] = mode
    return rows


def case_of(row: dict):
    if row["phase"] == "prefill":
        return int(row["length"])
    return int(row["batch"])


def aggregate_spans(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[float]] = defaultdict(list)
    for row in rows:
        key = (row["mode"], row["phase"], case_of(row), row["region"], row["name"])
        grouped[key].append(row["milliseconds"])
    aggregated = []
    repeats = INSTRUMENTED_REPEATS
    for key, values in sorted(grouped.items()):
        aggregated.append(
            {
                "mode": key[0],
                "phase": key[1],
                "case": key[2],
                "region": key[3],
                "name": key[4],
                "calls": len(values),
                "mean_ms": sum(values) / len(values),
                "total_ms_per_forward": sum(values) / repeats,
            }
        )
    return aggregated


def gemm_rows(rows: list[dict]) -> list[dict]:
    names = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head"}
    grouped: dict[tuple, dict] = {}
    for row in rows:
        if row["name"] not in names or row["shape"] is None:
            continue
        shape = tuple(int(item) for item in row["shape"])
        key = (row["mode"], row["phase"], case_of(row), row["name"], shape)
        item = grouped.setdefault(
            key,
            {
                "mode": row["mode"],
                "phase": row["phase"],
                "case": case_of(row),
                "name": row["name"],
                "shape": list(shape),
                "calls": 0,
                "total_ms": 0.0,
            },
        )
        item["calls"] += 1
        item["total_ms"] += row["milliseconds"]
    result = []
    for item in grouped.values():
        rows_m, kin, nout = item["shape"]
        flops = 2 * rows_m * kin * nout
        traffic = 2 * (rows_m * kin + kin * nout + rows_m * nout)
        seconds = item["total_ms"] / 1000.0 / item["calls"]
        achieved = flops / seconds / 1e12 if seconds > 0 else None
        intensity = flops / traffic
        item.update(
            {
                "flops": flops,
                "estimated_bytes": traffic,
                "arithmetic_intensity": intensity,
                "ridge_flops_per_byte": RIDGE_FLOPS_PER_BYTE,
                "roofline_side": "memory" if intensity < RIDGE_FLOPS_PER_BYTE else "compute",
                "achieved_tflops": achieved,
                "fraction_of_312_tflops": None if achieved is None else achieved / PEAK_BF16_TFLOPS,
            }
        )
        result.append(item)
    return sorted(result, key=lambda row: (row["mode"], row["phase"], row["case"], row["name"]))


def render(payload: dict) -> str:
    lines = [
        "# EXP-003 Report",
        "",
        f"- Agent: {payload['agent']}",
        f"- Date: {payload['date']}",
        "- Hardware: 4x NVIDIA A800 80GB PCIe, PCIe gen4 x16, no NVLink; this run uses cuda:0 only",
        f"- Device name: {payload['device_name']}",
        "- Driver/CUDA: driver 570.133.20, CUDA 12.8",
        f"- Python/PyTorch/Transformers: {payload['python']} / {payload['torch']} / {payload['transformers']}",
        f"- Repository commit: {payload['repository_commit']}",
        f"- Model revision: {payload['revision']}",
        "- Dtype and backend: bf16 sdpa",
        "- torch.compile: false",
        "",
        "## Objective",
        "",
        "Measure where unmodified K=2 time goes before any acceleration change. "
        "Compare the original model, the K=1 wrapper, and K=2. Quality is out of scope.",
        "",
        "## Exact configuration",
        "",
        f"Warmup {WARMUP}, repeats {REPEATS}, CUDA events on the current stream. "
        f"Prefill lengths {list(PREFILL_LENGTHS)}. Decode context {DECODE_CONTEXT}, one new token, batches {list(DECODE_BATCHES)}. "
        "Token ids are random integers in [3, vocab). The decode cache is restored outside the timed event. "
        f"Instrumented module times use {INSTRUMENTED_REPEATS} separate passes and are not included in the latency table. "
        f"Dense peak {PEAK_BF16_TFLOPS:.0f} TFLOPS and bandwidth {PEAK_BANDWIDTH_GBPS:.0f} GB/s come from the Lenovo ThinkSystem A800 80GB PCIe guide. "
        f"Ridge point {RIDGE_FLOPS_PER_BYTE:.1f} FLOP/byte. Estimated traffic assumes each input, weight, and output byte moves once.",
        "",
        "```text",
        "CUDA_VISIBLE_DEVICES=0 python -m experiments.exp003.run_exp003 --output-dir experiments/reports/EXP-003",
        "```",
        "",
        "## Commands",
        "",
        "```text",
        payload["command"],
        "```",
        "",
        "## Results",
        "",
        "| Mode | Phase | Batch | Length | Context | p50 ms | p95 ms | Tokens/s at p50 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["latency"]:
        lines.append(
            f"| {row['mode']} | {row['phase']} | {row['batch']} | {row['length']} | {row['context']} | "
            f"{row['p50_ms']:.3f} | {row['p95_ms']:.3f} | {row['tokens_per_s_p50']:.2f} |"
        )
    lines.extend(
        [
            "",
            "Module means below are GPU time from the instrumented passes. "
            "Attention includes its Linear modules, norms, KV update, and SDPA. MLP includes its Linear modules. "
            "KV update is the DynamicCache concatenation. The read of cached KV stays inside SDPA and is not separated.",
            "",
            "| Mode | Phase | Case | Region | Module | Calls | ms per forward |",
            "|---|---|---:|---|---|---:|---:|",
        ]
    )
    shown = {"decoder", "attention", "mlp", "input_layernorm", "post_attention_layernorm", "kv_update", "rope", "q_norm", "k_norm"}
    for row in payload["module_means"]:
        if row["name"] in shown and row["region"] in {"prelude", "loop0", "loop1", "coda", "rope"}:
            lines.append(
                f"| {row['mode']} | {row['phase']} | {row['case']} | {row['region']} | {row['name']} | "
                f"{row['calls']} | {row['total_ms_per_forward']:.4f} |"
            )
    lines.extend(
        [
            "",
            "| Mode | Phase | Case | GEMM | Shape M,K,N | Calls | ms/call | TFLOPS | FLOP/byte | Roofline side | Fraction of 312 |",
            "|---|---|---:|---|---|---:|---:|---:|---:|---|---:|",
        ]
    )
    for row in payload["gemms"]:
        lines.append(
            f"| {row['mode']} | {row['phase']} | {row['case']} | {row['name']} | "
            f"{row['shape'][0]},{row['shape'][1]},{row['shape'][2]} | {row['calls']} | "
            f"{row['total_ms'] / row['calls']:.4f} | {row['achieved_tflops']:.3f} | {row['arithmetic_intensity']:.2f} | "
            f"{row['roofline_side']} | {row['fraction_of_312_tflops']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Resource usage",
            "",
            f"Peak GPU memory: {payload['peak_gib']:.3f} GiB.",
            "",
            "## Failures and deviations",
            "",
            payload["deviations"],
            "",
            "## Recommendation",
            "",
            payload["recommendation"],
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    self_check()
    configure_runtime()
    device = torch.device("cuda:0")
    model_path = os.environ["MODEL_PATH"]
    model = LoopQwen3ForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device)
    prepare_model(model, "sdpa")
    vocab = int(model.config.vocab_size)
    latency = []
    failures = []
    modes = ("original", "k1", "k2")
    with torch.inference_mode():
        for length in PREFILL_LENGTHS:
            for mode in modes:
                try:
                    row = prefill_case(model, mode, length, vocab, device)
                    latency.append(row)
                    print(
                        f"prefill {mode} L={length} p50={row['p50_ms']:.3f} p95={row['p95_ms']:.3f}",
                        flush=True,
                    )
                except RuntimeError as exc:
                    torch.cuda.empty_cache()
                    failures.append({"mode": mode, "phase": "prefill", "length": length, "error": str(exc)})
                    print(f"prefill failed {mode} L={length}: {exc}", flush=True)
        for batch in DECODE_BATCHES:
            for mode in modes:
                try:
                    row = decode_case(model, mode, batch, vocab, device)
                    latency.append(row)
                    print(
                        f"decode {mode} B={batch} p50={row['p50_ms']:.3f} p95={row['p95_ms']:.3f}",
                        flush=True,
                    )
                except RuntimeError as exc:
                    torch.cuda.empty_cache()
                    failures.append({"mode": mode, "phase": "decode", "batch": batch, "error": str(exc)})
                    print(f"decode failed {mode} B={batch}: {exc}", flush=True)

    span = GpuSpan()
    handles, original_update = install_timers(model, span)
    raw_spans = []
    try:
        for repeat in range(INSTRUMENTED_REPEATS):
            for length in PREFILL_LENGTHS:
                ids = make_ids(1, length, vocab, device, seed=4000 + length)
                for mode in modes:
                    rows = instrument_once(model, span, mode, ids, None)
                    for row in rows:
                        row["phase"] = "prefill"
                        row["repeat"] = repeat
                        row["length"] = length
                    raw_spans.extend(rows)
            for batch in DECODE_BATCHES:
                context = make_ids(batch, DECODE_CONTEXT, vocab, device, seed=5000 + batch)
                token = make_ids(batch, 1, vocab, device, seed=6000 + batch)
                for mode in modes:
                    with torch.inference_mode():
                        primed = run_forward(model, mode, context, None)
                    rows = instrument_once(model, span, mode, token, primed.past_key_values)
                    for row in rows:
                        row["phase"] = "decode"
                        row["repeat"] = repeat
                        row["batch"] = batch
                    raw_spans.extend(rows)
                    del primed
                    torch.cuda.empty_cache()
    finally:
        remove_timers(handles, original_update)

    module_means = aggregate_spans(raw_spans)
    gemms = gemm_rows(raw_spans)
    reached = [row["fraction_of_312_tflops"] for row in gemms]
    memory_side = sum(row["roofline_side"] == "memory" for row in gemms)
    payload = {
        "agent": "cursor-grok-4.7",
        "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "repository_commit": "ec907c24fbc07574b2a91531d2df03f4e2dab7b6",
        "revision": PINNED_REVISION,
        "device_name": torch.cuda.get_device_name(device),
        "command": "CUDA_VISIBLE_DEVICES=0 python -m experiments.exp003.run_exp003 --output-dir experiments/reports/EXP-003",
        "peak_bf16_tflops": PEAK_BF16_TFLOPS,
        "peak_bandwidth_gbps": PEAK_BANDWIDTH_GBPS,
        "ridge_flops_per_byte": RIDGE_FLOPS_PER_BYTE,
        "latency": latency,
        "module_means": module_means,
        "gemms": gemms,
        "failures": failures,
        "peak_gib": torch.cuda.max_memory_allocated(device) / (1024**3),
        "deviations": (
            "Only cuda:0 and BF16 SDPA were used. Timing tokens are random, because quality is out of scope. "
            "The KV read is inside SDPA and is not timed separately from attention. "
            "GEMM bytes are an estimate, not a measured memory counter. "
            "Module times come from separate instrumented passes."
            + ("" if not failures else f" Failures: {json.dumps(failures)}")
        ),
        "recommendation": (
            f"{memory_side} of {len(gemms)} recorded GEMM shapes fall on the memory side of the {RIDGE_FLOPS_PER_BYTE:.1f} FLOP/byte ridge. "
            f"Achieved dense-BF16 fractions range from {min(reached):.4f} to {max(reached):.4f} of 312 TFLOPS. "
            "These timings describe the current path. They do not justify an acceleration change."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    stem = args.output_dir / f"{stamp}-cursor-grok47"
    stem.with_suffix(".json").write_text(json.dumps(payload))
    stem.with_suffix(".md").write_text(render(payload))
    print(f"wrote {stem.with_suffix('.md')}", flush=True)


if __name__ == "__main__":
    main()
