"""EXP-001: pair the two K=2 loop passes at every loop-block Linear input.

Definitions below are fixed before the Qwen3 run. They are not revised after
looking at the measured values.

Relative norm of one position is ||X2-X1||_2 / ||X1||_2. If ||X1||_2 < 1e-8
the ratio is undefined. A channel counts as sparse when
|X2-X1| <= 1e-3 * max(||X1||_inf, 1e-12). Energy rank is the smallest number
of singular values whose squared mass reaches 90, 95, or 99 percent of the
position-stacked difference matrix. A single position vector has rank 1, so
the rank is not reported per position.

The run records every loop-block Linear input. It does not support a speed claim.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from experiments.exp000.loop_qwen import LoopDynamicCache, LoopQwen3ForCausalLM
from experiments.exp000.run_exp000 import (
    PINNED_REVISION,
    configure_runtime,
    prepare_model,
)

LOOP_START = 12
LOOP_END = 24
DECODE_LEN = 16
REL_DENOM_MIN = 1e-8
SPARSITY_TAU = 1e-3
ENERGY_LEVELS = (0.90, 0.95, 0.99)
PROJECTION_NAMES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

SAMPLES = (
    {
        "name": "math",
        "user": (
            "Compute 84 * 3 / 2 step by step, then check the result by reversing "
            "the operations. Also compute 19 * 17 and 256 / 8, and say which of "
            "the three results is largest. Keep the explanation to plain arithmetic."
        ),
        "assistant": (
            "84 * 3 = 252, and 252 / 2 = 126. Reversing that gives 126 * 2 = 252 "
            "and 252 / 3 = 84. Next, 19 * 17 = 323. Finally, 256 / 8 = 32. "
            "Among 126, 323, and 32, the largest value is 323."
        ),
    },
    {
        "name": "code",
        "user": (
            "Write a Python function that returns the nth Fibonacci number using "
            "a loop, then show a second function that returns a list of the first "
            "n values. Do not use recursion. Include a short comment on the base cases."
        ),
        "assistant": (
            "def fibonacci(n):\n"
            "    # F(0) = 0 and F(1) = 1.\n"
            "    if n < 0:\n"
            "        raise ValueError(n)\n"
            "    a, b = 0, 1\n"
            "    for _ in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a\n"
            "\n"
            "def fibonacci_list(n):\n"
            "    return [fibonacci(i) for i in range(n)]\n"
        ),
    },
    {
        "name": "prose",
        "user": (
            "Explain in plain language why the sky looks blue in the daytime and "
            "why a sunset can look red. Keep the explanation qualitative and do "
            "not introduce equations."
        ),
        "assistant": (
            "Sunlight contains many colors. Air molecules scatter the shorter blue "
            "wavelengths more strongly than the red ones, so the daytime sky looks "
            "blue. Near sunset the light travels through more air, much of the blue "
            "light is scattered away, and the remaining direct light looks red."
        ),
    },
)


class InputCollector:
    """Read-only capture of loop-block Linear inputs. Hooks return None."""

    def __init__(self) -> None:
        self.enabled = False
        self.physical = -1
        self.iteration = -1
        self.origin = 0
        self.phase = ""
        self.rows: dict[tuple[str, int, str, int], list[tuple[int, torch.Tensor]]] = {}
        self.handles: list = []

    def layer_fn(self, model):
        def fn(physical: int, iteration: int):
            self.physical = int(physical)
            self.iteration = int(iteration)
            return model.model.layers[physical]

        return fn

    def install(self, model) -> None:
        for physical in range(LOOP_START, LOOP_END):
            layer = model.model.layers[physical]
            modules = {
                "q_proj": layer.self_attn.q_proj,
                "k_proj": layer.self_attn.k_proj,
                "v_proj": layer.self_attn.v_proj,
                "o_proj": layer.self_attn.o_proj,
                "gate_proj": layer.mlp.gate_proj,
                "up_proj": layer.mlp.up_proj,
                "down_proj": layer.mlp.down_proj,
            }
            for name, module in modules.items():
                self.handles.append(module.register_forward_pre_hook(self._hook(name)))

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def _hook(self, projection: str):
        def hook(module, args):
            if not self.enabled:
                return None
            if not (LOOP_START <= self.physical < LOOP_END):
                return None
            if self.iteration not in (0, 1):
                return None
            incoming = args[0]
            if incoming.ndim != 3 or incoming.shape[0] != 1:
                raise RuntimeError(f"expected [1, seq, dim], got {tuple(incoming.shape)}")
            cloned = incoming.detach().to(device="cpu", dtype=torch.float32).contiguous()
            key = (self.phase, self.physical, projection, self.iteration)
            bucket = self.rows.setdefault(key, [])
            for offset in range(cloned.shape[1]):
                bucket.append((self.origin + offset, cloned[0, offset].clone()))
            return None

        return hook


def self_check() -> None:
    first = torch.tensor([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0]], dtype=torch.float64)
    second = torch.tensor([[6.0, 0.0, 0.0], [0.0, 4.0, 0.0]], dtype=torch.float64)
    stats = pair_stats(first, second)
    if abs(stats["per_position_rel"][0] - 1.0) > 1e-12:
        raise AssertionError(stats["per_position_rel"])
    if stats["per_position_rel"][1] != 0.0:
        raise AssertionError(stats["per_position_rel"])
    if stats["rank_90"] != 1 or stats["rank_99"] != 1:
        raise AssertionError(stats)
    zero = pair_stats(first, first)
    if zero["rank_90"] != 0 or zero["rel_max"] != 0.0:
        raise AssertionError(zero)
    tiny = first.clone()
    tiny[0, 1] = 1e-6
    sparse = pair_stats(first, tiny)
    if sparse["per_position_sparsity"][0] != 1.0:
        raise AssertionError(sparse)


def relative_norm(candidate: torch.Tensor, reference: torch.Tensor) -> float | None:
    numer = torch.linalg.vector_norm(candidate - reference).item()
    denom = torch.linalg.vector_norm(reference).item()
    if not math.isfinite(numer) or not math.isfinite(denom) or denom < REL_DENOM_MIN:
        return None
    return numer / denom


def energy_ranks(diff: torch.Tensor) -> dict[str, int]:
    if diff.ndim != 2:
        raise ValueError(diff.shape)
    values = torch.linalg.svdvals(diff.to(torch.float64))
    energy = values.square()
    total = energy.sum()
    if float(total) <= 0.0:
        return {"rank_90": 0, "rank_95": 0, "rank_99": 0, "max_rank": int(values.numel())}
    cumulative = torch.cumsum(energy, 0) / total
    ranks = {}
    for level, name in zip(ENERGY_LEVELS, ("rank_90", "rank_95", "rank_99")):
        ranks[name] = int(torch.searchsorted(cumulative, level, right=False).item() + 1)
    ranks["max_rank"] = int(values.numel())
    return ranks


def pair_stats(first: torch.Tensor, second: torch.Tensor) -> dict:
    if first.shape != second.shape or first.ndim != 2:
        raise ValueError((first.shape, second.shape))
    rels = []
    cosines = []
    sparsities = []
    for position in range(first.shape[0]):
        left = first[position]
        right = second[position]
        rels.append(relative_norm(right, left))
        denom = torch.linalg.vector_norm(left) * torch.linalg.vector_norm(right)
        if float(denom) < REL_DENOM_MIN:
            cosines.append(None)
        else:
            cosines.append(float(torch.dot(left, right) / denom))
        scale = max(float(torch.linalg.vector_norm(left, ord=float("inf"))), 1e-12)
        sparsities.append(float(torch.mean((torch.abs(right - left) <= SPARSITY_TAU * scale).float()).item()))
    defined = [value for value in rels if value is not None]
    cosine_defined = [value for value in cosines if value is not None]
    ranks = energy_ranks(second - first)
    generator = torch.Generator().manual_seed(0)
    shuffled = second[torch.randperm(second.shape[0], generator=generator)]
    shuffled_rels = [
        relative_norm(shuffled[position], first[position]) for position in range(first.shape[0])
    ]
    shuffled_defined = [value for value in shuffled_rels if value is not None]
    return {
        "shape": [int(first.shape[0]), int(first.shape[1])],
        "n_positions": int(first.shape[0]),
        "n_undefined_rel": int(sum(value is None for value in rels)),
        "rel_mean": _mean(defined),
        "rel_p50": _quantile(defined, 0.50),
        "rel_p95": _quantile(defined, 0.95),
        "rel_max": max(defined) if defined else None,
        "cosine_mean": _mean(cosine_defined),
        "sparsity_mean": _mean(sparsities),
        "shuffle_rel_mean": _mean(shuffled_defined),
        "per_position_rel": rels,
        "per_position_cosine": cosines,
        "per_position_sparsity": sparsities,
        **ranks,
    }


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(torch.quantile(torch.tensor(values, dtype=torch.float64), q).item())


def tokenize_samples(tokenizer) -> list[dict]:
    encoded = []
    for sample in SAMPLES:
        messages = [
            {"role": "user", "content": sample["user"]},
            {"role": "assistant", "content": sample["assistant"]},
        ]
        ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=True,
            return_tensors="pt",
        )
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        if ids.ndim != 2 or ids.shape[0] != 1:
            raise RuntimeError(f"{sample['name']} token shape {tuple(ids.shape)}")
        if ids.shape[1] <= DECODE_LEN + 8:
            raise RuntimeError(f"{sample['name']} has only {ids.shape[1]} tokens")
        encoded.append(
            {
                "name": sample["name"],
                "input_ids": ids,
                "n_tokens": int(ids.shape[1]),
                "prompt_len": int(ids.shape[1] - DECODE_LEN),
                "decode_len": DECODE_LEN,
            }
        )
    return encoded


def replay(model, collector: InputCollector, input_ids: torch.Tensor, prompt_len: int, enabled: bool):
    collector.enabled = enabled
    collector.rows = {}
    cache = LoopDynamicCache()
    layer_fn = collector.layer_fn(model)
    collector.phase = "prefill"
    collector.origin = 0
    output = model.loop_forward(
        input_ids[:, :prompt_len],
        past_key_values=cache,
        use_cache=True,
        k=2,
        layer_fn=layer_fn,
    )
    logits = [output.logits.detach().to(device="cpu", dtype=torch.float32)]
    collector.phase = "decode"
    for position in range(prompt_len, input_ids.shape[1]):
        collector.origin = position
        output = model.loop_forward(
            input_ids[:, position : position + 1],
            past_key_values=output.past_key_values,
            use_cache=True,
            k=2,
            layer_fn=layer_fn,
        )
        logits.append(output.logits.detach().to(device="cpu", dtype=torch.float32))
    collector.enabled = False
    return logits, collector.rows


def compare_logits(left: list[torch.Tensor], right: list[torch.Tensor]) -> dict:
    if len(left) != len(right):
        raise RuntimeError("logit step count changed")
    worst = 0.0
    for first, second in zip(left, right):
        if first.shape != second.shape:
            raise RuntimeError((first.shape, second.shape))
        worst = max(worst, float(torch.max(torch.abs(first - second)).item()))
    return {"max_abs": worst, "n_steps": len(left), "match": worst == 0.0}


def stack_rows(rows: list[tuple[int, torch.Tensor]], expected: range) -> torch.Tensor:
    positions = [position for position, _ in rows]
    if positions != list(expected):
        raise RuntimeError(f"positions {positions[:8]}... != {list(expected)[:8]}... ({len(positions)} vs {len(expected)})")
    return torch.stack([tensor for _, tensor in rows], dim=0)


def summarize(sample: dict, rows: dict) -> list[dict]:
    groups = []
    phases = {
        "prefill": range(0, sample["prompt_len"]),
        "decode": range(sample["prompt_len"], sample["n_tokens"]),
    }
    for phase, expected in phases.items():
        for physical in range(LOOP_START, LOOP_END):
            for projection in PROJECTION_NAMES:
                first_rows = rows.get((phase, physical, projection, 0))
                second_rows = rows.get((phase, physical, projection, 1))
                if first_rows is None or second_rows is None:
                    raise RuntimeError(f"missing capture {sample['name']} {phase} {physical} {projection}")
                stats = pair_stats(
                    stack_rows(first_rows, expected),
                    stack_rows(second_rows, expected),
                )
                groups.append(
                    {
                        "sample": sample["name"],
                        "phase": phase,
                        "layer": physical,
                        "projection": projection,
                        **stats,
                    }
                )
    return groups


def render(payload: dict) -> str:
    lines = [
        "# EXP-001 Report",
        "",
        f"- Agent: {payload['agent']}",
        f"- Date: {payload['date']}",
        "- Hardware: 4x NVIDIA A800 80GB PCIe, PCIe gen4 x16, no NVLink; this run uses cuda:0 only",
        "- Driver/CUDA: driver 570.133.20, CUDA 12.8",
        f"- Python/PyTorch/Transformers: {payload['python']} / {payload['torch']} / {payload['transformers']}",
        f"- Repository commit: {payload['repository_commit']}",
        f"- Model revision: {payload['revision']}",
        "- Dtype: fp32 eager",
        "- Attention backend: eager on cuda:0",
        "- torch.compile: false",
        "",
        "## Objective",
        "",
        "Measure whether the two K=2 executions of the same physical Linear see different inputs. "
        "The measured modules are q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, and down_proj "
        "in physical layers [12, 24). This report does not claim a speedup.",
        "",
        "## Exact configuration",
        "",
        "K=2 reuses the physical loop block and keeps a separate KV slot per iteration. "
        "Position ids are the original token positions. Prefill is one cached forward of the fixed prefix. "
        "Decode feeds the fixed suffix one token at a time. The suffix is part of the tokenized chat, not a sample. "
        "Collection is a forward pre-hook that copies the Linear input and returns None.",
        "",
        f"Relative norm uses denominator floor {REL_DENOM_MIN}. "
        f"A channel is sparse when its absolute difference is at most {SPARSITY_TAU} times the input max-abs, "
        "with a floor of 1e-12. Energy rank uses an SVD of the stacked per-position difference. "
        "The shuffled column permutes round-2 positions with a generator seeded at 0.",
        "",
        "```text",
        "CUDA_VISIBLE_DEVICES=0 python -m experiments.exp001.run_exp001 --output-dir experiments/reports/EXP-001",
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
        f"Collection on versus off, max abs logit difference: {payload['output_match']['max_abs']:.6e}. "
        f"Steps compared: {payload['output_match']['n_steps']}.",
        "",
        "| Sample | Tokens | Prefill | Decode |",
        "|---|---:|---:|---:|",
    ]
    for sample in payload["samples"]:
        lines.append(
            f"| {sample['name']} | {sample['n_tokens']} | {sample['prompt_len']} | {sample['decode_len']} |"
        )
    lines.extend(
        [
            "",
            "| Sample | Phase | Layer | Projection | Shape | Rel mean | Rel p95 | Cosine mean | Sparsity mean | Rank 90 | Rank 95 | Rank 99 | Shuffled rel mean |",
            "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["groups"]:
        lines.append(
            "| {sample} | {phase} | {layer} | {projection} | {shape} | {rel_mean} | {rel_p95} | {cosine_mean} | {sparsity_mean} | {rank_90} | {rank_95} | {rank_99} | {shuffle_rel_mean} |".format(
                sample=row["sample"],
                phase=row["phase"],
                layer=row["layer"],
                projection=row["projection"],
                shape="x".join(str(item) for item in row["shape"]),
                rel_mean=_fmt(row["rel_mean"]),
                rel_p95=_fmt(row["rel_p95"]),
                cosine_mean=_fmt(row["cosine_mean"]),
                sparsity_mean=_fmt(row["sparsity_mean"]),
                rank_90=row["rank_90"],
                rank_95=row["rank_95"],
                rank_99=row["rank_99"],
                shuffle_rel_mean=_fmt(row["shuffle_rel_mean"]),
            )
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


def _fmt(value) -> str:
    if value is None:
        return "undefined"
    return f"{value:.6e}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    self_check()
    configure_runtime()
    model_path = os.environ["MODEL_PATH"]
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    samples = tokenize_samples(tokenizer)
    for sample in samples:
        print(
            f"tokens {sample['name']}: n={sample['n_tokens']} prefill={sample['prompt_len']} decode={sample['decode_len']}",
            flush=True,
        )
    model = LoopQwen3ForCausalLM.from_pretrained(
        model_path,
        dtype=torch.float32,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device)
    prepare_model(model, "eager")
    collector = InputCollector()
    collector.install(model)
    groups = []
    matches = []
    try:
        for sample in samples:
            ids = sample["input_ids"].to(device)
            with torch.inference_mode():
                off_logits, _ = replay(model, collector, ids, sample["prompt_len"], enabled=False)
                on_logits, rows = replay(model, collector, ids, sample["prompt_len"], enabled=True)
            match = compare_logits(off_logits, on_logits)
            match["sample"] = sample["name"]
            matches.append(match)
            print(f"output match {sample['name']}: max_abs={match['max_abs']:.6e}", flush=True)
            groups.extend(summarize(sample, rows))
            print(f"summarized {sample['name']}: {len(groups)} groups", flush=True)
    finally:
        collector.remove()
    worst = max(item["max_abs"] for item in matches)
    output_match = {"max_abs": worst, "n_steps": sum(item["n_steps"] for item in matches), "per_sample": matches}
    matched = worst == 0.0
    payload = {
        "agent": "cursor-grok-4.7",
        "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "repository_commit": "ec907c24fbc07574b2a91531d2df03f4e2dab7b6",
        "revision": PINNED_REVISION,
        "command": "CUDA_VISIBLE_DEVICES=0 python -m experiments.exp001.run_exp001 --output-dir experiments/reports/EXP-001",
        "definitions": {
            "relative_norm": "||X2-X1||_2 / ||X1||_2",
            "denominator_floor": REL_DENOM_MIN,
            "sparsity_tau": SPARSITY_TAU,
            "energy_levels": list(ENERGY_LEVELS),
            "rank_matrix": "rows are token positions, columns are Linear input channels",
            "shuffle_seed": 0,
        },
        "samples": [
            {
                "name": sample["name"],
                "n_tokens": sample["n_tokens"],
                "prompt_len": sample["prompt_len"],
                "decode_len": sample["decode_len"],
                "token_ids": sample["input_ids"][0].tolist(),
            }
            for sample in samples
        ],
        "output_match": output_match,
        "groups": groups,
        "peak_gib": torch.cuda.max_memory_allocated(device) / (1024**3),
        "deviations": (
            "Only cuda:0 and FP32 eager were used. BF16 was not used for this measurement. "
            "Decode tokens are the last 16 tokens of a fixed chat sequence, not sampled tokens. "
            "Energy rank is computed on the stacked positions because one position is a vector. "
            "The shuffled relative norm is the optional protocol control."
        ),
        "recommendation": (
            "The collection does not change logits, so the paired inputs are from the unmodified K=2 forward. "
            "Use the table as a description of the two-pass input difference. Do not read it as an acceleration result."
            if matched
            else "Collection changed the logits. Do not use these pairs as evidence until that difference is removed."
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
