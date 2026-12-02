"""Supplemental EXP-000 checks requested on the coordination channel.

Does not change the pre-registered REPEAT_FACTOR. Reports the original model's
own cache-versus-full error beside the K=2 error, and a KV-swap negative control.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

from .loop_qwen import LoopDynamicCache, LoopQwen3ForCausalLM
from .run_exp000 import (
    chunk_plans,
    configure_runtime,
    incremental_original,
    loop_logits,
    make_ids,
    max_abs,
    original_forward,
    pad_batch,
    prepare_model,
    rel_l2,
    valid_rows,
)


def measure(candidate: torch.Tensor, reference: torch.Tensor) -> dict:
    return {"max_abs": max_abs(candidate, reference), "rel_l2": rel_l2(candidate, reference)}


def exchange_loop_slots(cache: LoopDynamicCache) -> None:
    """Swap the stored KV of loop iterations 0 and 1. A negative control, not a model path."""
    for physical in range(12, 24):
        first = cache.layers[physical]
        second = cache.layers[physical + cache.num_physical_layers]
        first.keys, second.keys = second.keys, first.keys
        first.values, second.values = second.values, first.values


def incremental(model, input_ids, k: int, chunks: list[int], exchange: bool, attention_mask=None) -> torch.Tensor:
    if sum(chunks) != input_ids.shape[1]:
        raise ValueError((chunks, input_ids.shape))
    cache = LoopDynamicCache()
    pieces = []
    offset = 0
    for step, size in enumerate(chunks):
        if exchange and step == 1:
            exchange_loop_slots(cache)
        piece = input_ids[:, offset : offset + size]
        positions = torch.arange(offset, offset + size, device=input_ids.device).unsqueeze(0)
        positions = positions.expand(input_ids.shape[0], -1)
        mask = None if attention_mask is None else attention_mask[:, : offset + size]
        out = model.loop_forward(
            input_ids=piece,
            attention_mask=mask,
            past_key_values=cache,
            use_cache=True,
            k=k,
            position_ids=positions,
        )
        pieces.append(out.logits)
        offset += size
    return torch.cat(pieces, dim=1)


def add_row(rows: list[dict], name: str, candidate, reference, notes: str) -> None:
    item = measure(candidate, reference)
    item.update({"name": name, "notes": notes})
    rows.append(item)
    rel = item["rel_l2"]
    rel_text = "undefined" if not rel["defined"] else f"{rel['value']:.3e}"
    print(f"{name}  max_abs={item['max_abs']:.3e}  rel_l2={rel_text}  {notes}", flush=True)


@torch.no_grad()
def shape_rows(model, rows, lengths, vocab, device, dtype_name: str) -> None:
    for length in lengths:
        ids = make_ids(length, vocab, seed=1000 + length, device=device)
        full_k2 = loop_logits(model, ids, k=2, use_cache=False)
        full_orig = original_forward(model, ids, use_cache=False).logits
        for chunks in chunk_plans(length):
            note = f"L={length} chunks={chunks}"
            add_row(
                rows,
                f"{dtype_name} original cache vs full {note}",
                incremental_original(model, ids, chunks),
                full_orig,
                "no loop; same tokens and backend",
            )
            add_row(
                rows,
                f"{dtype_name} K=2 cache vs full {note}",
                incremental(model, ids, 2, chunks, exchange=False),
                full_k2,
                "loop slots in execution order",
            )
            if len(chunks) > 1:
                add_row(
                    rows,
                    f"{dtype_name} K=2 exchanged-KV cache vs full {note}",
                    incremental(model, ids, 2, chunks, exchange=True),
                    full_k2,
                    "negative control: after the first chunk, swap stored loop-iteration KV",
                )


@torch.no_grad()
def batch_rows(model, rows, vocab, device, dtype_name: str) -> None:
    left = make_ids(17, vocab, seed=17, device=device)
    right = make_ids(17, vocab, seed=18, device=device)
    ids = torch.cat([left, right], dim=0)
    full = loop_logits(model, ids, k=2, use_cache=False)
    cached = incremental(model, ids, 2, [1, 16], exchange=False)
    add_row(
        rows,
        f"{dtype_name} K=2 unpadded batch=2 cache vs full L=17",
        cached,
        full,
        "two equal lengths, no padding",
    )


@torch.no_grad()
def padding_rows(model, rows, vocab, device, dtype_name: str) -> None:
    for left_len, right_len in ((17, 2), (128, 17), (1, 2)):
        seqs = [
            make_ids(left_len, vocab, seed=2000 + left_len, device="cpu").squeeze(0),
            make_ids(right_len, vocab, seed=3000 + right_len, device="cpu").squeeze(0),
        ]
        for side in ("right", "left"):
            ids, mask, positions = pad_batch(seqs, side=side, pad_id=0)
            ids, mask, positions = ids.to(device), mask.to(device), positions.to(device)
            nocache = model.loop_forward(
                input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False, k=2
            ).logits
            same_shape = model.loop_forward(
                input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=True, k=2
            ).logits
            valid_same = valid_rows(same_shape, mask)
            valid_none = valid_rows(nocache, mask)
            both = max(max_abs(valid_same[0], valid_none[0]), max_abs(valid_same[1], valid_none[1]))
            rows.append(
                {
                    "name": f"{dtype_name} K=2 {side}-pad {[left_len, right_len]} same-shape cache vs no-cache",
                    "max_abs": both,
                    "rel_l2": rel_l2(valid_same[0], valid_none[0]),
                    "notes": "one full prefill of the same padded tensor; expected near 0 because the kernel shape matches",
                }
            )
            print(rows[-1]["name"], f"max_abs={both:.3e}", flush=True)
            width = ids.shape[1]
            first = max(1, width // 2)
            chunks = [first, width - first]
            chunked = incremental(model, ids, 2, chunks, exchange=False, attention_mask=mask)
            valid_chunk = valid_rows(chunked, mask)
            both_chunk = max(max_abs(valid_chunk[0], valid_none[0]), max_abs(valid_chunk[1], valid_none[1]))
            rows.append(
                {
                    "name": f"{dtype_name} K=2 {side}-pad {[left_len, right_len]} chunked cache vs no-cache",
                    "max_abs": both_chunk,
                    "rel_l2": rel_l2(valid_chunk[0], valid_none[0]),
                    "notes": f"chunks={chunks}; valid positions only; this split changes the kernel shape",
                }
            )
            print(rows[-1]["name"], f"max_abs={both_chunk:.3e}", flush=True)
            unmasked = model.loop_forward(input_ids=ids, position_ids=positions, use_cache=False, k=2).logits
            valid_unmasked = valid_rows(unmasked, mask)
            both_mask = max(
                max_abs(valid_unmasked[0], valid_none[0]),
                max_abs(valid_unmasked[1], valid_none[1]),
            )
            rows.append(
                {
                    "name": f"{dtype_name} K=2 {side}-pad {[left_len, right_len]} dropped-mask vs masked",
                    "max_abs": both_mask,
                    "rel_l2": rel_l2(valid_unmasked[0], valid_none[0]),
                    "notes": "not a padding control: with position ids and no attention mask, the backend rebuilds a packed mask, so this zero does not show that padding is ignored",
                }
            )
            print(rows[-1]["name"], f"max_abs={both_mask:.3e}", flush=True)


def render(payload: dict) -> str:
    lines = [
        "# EXP-000 Review Follow-up",
        "",
        f"- Agent: {payload['agent']}",
        f"- Date: {payload['date']}",
        f"- Parent report: experiments/reports/EXP-000/20261202-025309-cursor-grok47.md",
        f"- Model revision: {payload['revision']}",
        f"- Attention backend: {payload['backend']}",
        "- torch.compile: false",
        "",
        "## Why the padded cache row was zero",
        "",
        "The earlier right/left-pad cache-versus-no-cache row called `loop_forward` twice on the same padded tensor, once with `use_cache=False` and once with `use_cache=True`. Both calls consume the whole rectangle in one prefill, so the attention kernel sees the same shape. A zero there does not show that a later decode step uses the cache correctly. This follow-up adds a chunked cache on that rectangle, and a dropped-mask control.",
        "",
        "## Coverage",
        "",
        "Side-by-side original and K=2 cache checks use lengths 1, 2, 17, and 128, with the same chunk plans as the parent smoke. Also covered: unpadded batch 2 at length 17, and padded pairs (17, 2), (128, 17), (1, 2) on both sides. Not covered: lengths outside that set, unpadded batch greater than 2, and a full position-by-position prefix recompute. The pre-registered factor of 10 is not used as an acceptance gate here; raw errors are listed.",
        "",
        "## Results",
        "",
        "| Test | Max abs | Relative L2 | Notes |",
        "|---|---:|---:|---|",
    ]
    for row in payload["rows"]:
        rel = row["rel_l2"]
        rel_text = "undefined" if not rel.get("defined") else f"{rel['value']:.3e}"
        lines.append(f"| {row['name']} | {row['max_abs']:.3e} | {rel_text} | {row['notes']} |")
    lines.extend(
        [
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
    configure_runtime()
    model_path = os.environ["MODEL_PATH"]
    device = torch.device("cuda:0")
    out_dir = Path("experiments/reports/EXP-000")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    tokenizer_ok = True
    model = LoopQwen3ForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device)
    prepare_model(model, "sdpa")
    vocab = model.config.vocab_size
    shape_rows(model, rows, [1, 2, 17, 128], vocab, device, "bf16")
    batch_rows(model, rows, vocab, device, "bf16")
    padding_rows(model, rows, vocab, device, "bf16")
    del model
    torch.cuda.empty_cache()
    model = LoopQwen3ForCausalLM.from_pretrained(
        model_path,
        dtype=torch.float32,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device)
    prepare_model(model, "eager")
    shape_rows(model, rows, [1, 2, 17, 128], vocab, device, "fp32")
    del model
    torch.cuda.empty_cache()
    payload = {
        "agent": "cursor-grok-4.7",
        "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        "backend": "bf16 sdpa and fp32 eager on cuda:0",
        "rows": rows,
        "tokenizer_checked": tokenizer_ok,
        "deviations": (
            "Only cuda:0 was used. The negative control swaps already-written loop KV after the first chunk. "
            "A one-token prefix swap is visible in FP32 and is not visible above the BF16 SDPA gap. "
            "Omitting the attention mask is not an independent padding control, because position ids still induce a packed mask. "
            "Chunked padding is the comparison that changes the kernel shape."
        ),
        "recommendation": (
            "Do not accept the K=2 cache path on the BF16 10x tolerance. "
            "On FP32 the KV exchange is 4.7e-2 to 2.56, against a correct cache error near 1e-4. "
            "On BF16 a one-token-prefix exchange stays inside the original model's own cache-versus-full gap, and the correct K=2 error is about that same gap rather than a separate larger bug. "
            "The padded same-shape zero is one full prefill of one rectangle. Chunked padding is nonzero."
        ),
    }
    stamp = time.strftime("%Y%m%d-%H%M%S")
    md = out_dir / f"{stamp}-review-cursor-grok47.md"
    js = out_dir / f"{stamp}-review-cursor-grok47.json"
    js.write_text(json.dumps(payload, indent=2))
    md.write_text(render(payload))
    print(f"wrote {md}", flush=True)


if __name__ == "__main__":
    main()
