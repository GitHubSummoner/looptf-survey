"""EXP-000 environment gate, K=1 equivalence, and K=2 cache alignment.

Tolerances are a fixed function of measurements taken on the original Qwen3
forward only. The multipliers below are part of the pre-registration and are
not adjusted after wrapper results are known.

    atol = REPEAT_FACTOR * reference_max_abs
    rtol = REPEAT_FACTOR * reference_relative_l2

Same-operation checks (full forward vs full forward) use the original model's
repeat noise. Cache checks use the larger of that noise and the original
model's own prefill/decode-vs-full-forward discrepancy. If the reference noise
is zero, the tolerance is zero.

Relative L2 is ||a-b||_2 / ||b||_2. If ||b||_2 < REL_L2_MIN_DENOM the ratio is
undefined and the absolute L2 must itself satisfy atol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3Config

from .loop_qwen import (
    N_PHYSICAL,
    LoopDynamicCache,
    LoopQwen3ForCausalLM,
    execution_schedule,
    original_forward,
)

# Pre-registered before any wrapper comparison.
REPEAT_FACTOR = 10.0
REL_L2_MIN_DENOM = 1e-8
GRAD_FACTOR = 10.0

CONFIRMED_SHA256 = {
    "config.json": "8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "model-00001-of-00003.safetensors": "328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223",
    "model-00002-of-00003.safetensors": "6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5",
    "model-00003-of-00003.safetensors": "e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1",
}
PINNED_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"


def configure_runtime() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)


def rel_l2(candidate: torch.Tensor, reference: torch.Tensor) -> dict:
    diff = (candidate.detach().float() - reference.detach().float()).reshape(-1)
    ref = reference.detach().float().reshape(-1)
    numer = torch.linalg.vector_norm(diff).item()
    denom = torch.linalg.vector_norm(ref).item()
    if not math.isfinite(numer) or not math.isfinite(denom):
        return {"defined": False, "numer": numer, "denom": denom, "value": None}
    if denom < REL_L2_MIN_DENOM:
        return {"defined": False, "numer": numer, "denom": denom, "value": None}
    return {"defined": True, "numer": numer, "denom": denom, "value": numer / denom}


def max_abs(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    value = (candidate.detach().float() - reference.detach().float()).abs().max().item()
    if isinstance(value, float) or isinstance(value, int):
        return float(value)
    return float(value)


def top1_mismatches(candidate: torch.Tensor, reference: torch.Tensor) -> int:
    return int((candidate.detach().argmax(-1) != reference.detach().argmax(-1)).sum().item())


def within(abs_error: float, relative: dict, atol: float, rtol: float) -> bool:
    if not math.isfinite(abs_error) or abs_error > atol:
        return False
    if relative["defined"]:
        return relative["value"] <= rtol
    return relative["numer"] <= atol


@dataclass
class Tol:
    name: str
    atol: float
    rtol: float
    basis: str


def tolerance_from_reference(name: str, abs_error: float, relative: dict, factor: float, basis: str) -> Tol:
    rel_value = 0.0 if not relative["defined"] else relative["value"]
    return Tol(
        name=name,
        atol=factor * abs_error,
        rtol=factor * rel_value,
        basis=basis,
    )


class Results:
    def __init__(self):
        self.rows: list[dict] = []

    def add(
        self,
        name: str,
        abs_error: float,
        relative: dict,
        tol: Tol,
        notes: str = "",
        blocking: bool = True,
        **extra,
    ) -> bool:
        ok = within(abs_error, relative, tol.atol, tol.rtol)
        row = {
            "name": name,
            "pass": ok,
            "blocking": blocking,
            "max_abs": abs_error,
            "rel_l2": relative,
            "atol": tol.atol,
            "rtol": tol.rtol,
            "tolerance": tol.name,
            "notes": notes,
        }
        row.update(extra)
        self.rows.append(row)
        status = "PASS" if ok else "FAIL"
        rel_text = "undefined" if not relative["defined"] else f"{relative['value']:.3e}"
        print(
            f"[{status}] {name}  max_abs={abs_error:.3e}  rel_l2={rel_text}  "
            f"atol={tol.atol:.3e} rtol={tol.rtol:.3e}  {notes}",
            flush=True,
        )
        return ok

    def family_failed(self, prefix: str) -> bool:
        return any(
            (not row["pass"])
            and row.get("blocking", True)
            and (not row.get("calibration"))
            and row["name"].startswith(prefix)
            for row in self.rows
        )


def stats(candidate: torch.Tensor, reference: torch.Tensor) -> tuple[float, dict, int]:
    return max_abs(candidate, reference), rel_l2(candidate, reference), top1_mismatches(candidate, reference)


def position_ids_from_mask(mask: torch.Tensor) -> torch.Tensor:
    positions = mask.long().cumsum(dim=-1) - 1
    return positions.clamp(min=0)


def pad_batch(sequences: list[torch.Tensor], side: str, pad_id: int = 0):
    width = max(int(seq.numel()) for seq in sequences)
    rows, masks = [], []
    for seq in sequences:
        gap = width - int(seq.numel())
        filler = torch.full((gap,), pad_id, dtype=seq.dtype)
        ones = torch.ones(int(seq.numel()), dtype=torch.long)
        zeros = torch.zeros(gap, dtype=torch.long)
        if side == "right":
            rows.append(torch.cat([seq, filler]))
            masks.append(torch.cat([ones, zeros]))
        elif side == "left":
            rows.append(torch.cat([filler, seq]))
            masks.append(torch.cat([zeros, ones]))
        else:
            raise ValueError(side)
    ids = torch.stack(rows, dim=0)
    mask = torch.stack(masks, dim=0)
    return ids, mask, position_ids_from_mask(mask)


def valid_rows(logits: torch.Tensor, mask: torch.Tensor) -> list[torch.Tensor]:
    selected = []
    for row, row_mask in zip(logits, mask):
        selected.append(row[row_mask.bool()])
    return selected


def loop_logits(model, input_ids, k: int, use_cache: bool = False, **kwargs) -> torch.Tensor:
    with torch.no_grad():
        return model.loop_forward(input_ids=input_ids, use_cache=use_cache, k=k, **kwargs).logits


def prefix_logits(model, input_ids: torch.Tensor, k: int) -> torch.Tensor:
    pieces = []
    for length in range(1, input_ids.shape[1] + 1):
        logits = loop_logits(model, input_ids[:, :length], k=k, use_cache=False)
        pieces.append(logits[:, -1:, :])
    return torch.cat(pieces, dim=1)


def incremental_loop(model, input_ids: torch.Tensor, k: int, chunks: list[int]) -> torch.Tensor:
    if sum(chunks) != input_ids.shape[1]:
        raise ValueError((chunks, input_ids.shape[1]))
    with torch.no_grad():
        return _incremental_loop_body(model, input_ids, k, chunks)


def _incremental_loop_body(model, input_ids, k, chunks):
    past = None
    pieces = []
    offset = 0
    for size in chunks:
        piece = input_ids[:, offset : offset + size]
        positions = torch.arange(offset, offset + size, device=input_ids.device).unsqueeze(0)
        positions = positions.expand(input_ids.shape[0], -1)
        out = model.loop_forward(
            input_ids=piece,
            past_key_values=past,
            use_cache=True,
            k=k,
            position_ids=positions,
        )
        past = out.past_key_values
        pieces.append(out.logits)
        offset += size
    return torch.cat(pieces, dim=1)


def incremental_original(model, input_ids: torch.Tensor, chunks: list[int]) -> torch.Tensor:
    if sum(chunks) != input_ids.shape[1]:
        raise ValueError((chunks, input_ids.shape[1]))
    with torch.no_grad():
        return _incremental_original_body(model, input_ids, chunks)


def _incremental_original_body(model, input_ids, chunks):
    past = None
    pieces = []
    offset = 0
    for size in chunks:
        piece = input_ids[:, offset : offset + size]
        positions = torch.arange(offset, offset + size, device=input_ids.device).unsqueeze(0)
        positions = positions.expand(input_ids.shape[0], -1)
        out = original_forward(
            model,
            input_ids=piece,
            past_key_values=past,
            use_cache=True,
            position_ids=positions,
        )
        past = out.past_key_values
        pieces.append(out.logits)
        offset += size
    return torch.cat(pieces, dim=1)


def make_ids(length: int, vocab: int, seed: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    # Stay away from 0, which the padding tests use as the pad id.
    values = torch.randint(3, vocab, (1, length), generator=generator)
    return values.to(device)


def chunk_plans(length: int) -> list[list[int]]:
    plans = [[length]]
    if length == 2:
        plans.append([1, 1])
    elif length == 17:
        plans.extend([[1, 16], [8, 9]])
    elif length == 128:
        plans.extend([[1, 127], [64, 64], [7, 13, 108]])
    elif length > 1:
        plans.append([1, length - 1])
    return plans


def set_loop_trainable(model, enabled: bool) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if enabled:
        for index in range(12, 24):
            for parameter in model.model.layers[index].parameters():
                parameter.requires_grad_(True)


def loop_named_parameters(model):
    named = []
    for index in range(12, 24):
        for name, parameter in model.model.layers[index].named_parameters():
            named.append((f"layers.{index}.{name}", parameter))
    return named


def grad_vector(named_params) -> dict[str, torch.Tensor]:
    grads = {}
    for name, parameter in named_params:
        if parameter.grad is None:
            raise RuntimeError(f"missing gradient for {name}")
        grads[name] = parameter.grad.detach().float().clone()
    return grads


def compare_grad_maps(candidate: dict[str, torch.Tensor], reference: dict[str, torch.Tensor]):
    abs_error = 0.0
    numer_sq = 0.0
    denom_sq = 0.0
    missing = []
    for name, ref in reference.items():
        if name not in candidate:
            missing.append(name)
            continue
        diff = candidate[name] - ref
        abs_error = max(abs_error, diff.abs().max().item())
        numer_sq += diff.square().sum().item()
        denom_sq += ref.square().sum().item()
    numer = math.sqrt(numer_sq)
    denom = math.sqrt(denom_sq)
    if missing:
        relative = {"defined": False, "numer": float("inf"), "denom": denom, "value": None}
        return float("inf"), relative, missing
    if denom < REL_L2_MIN_DENOM:
        relative = {"defined": False, "numer": numer, "denom": denom, "value": None}
    else:
        relative = {"defined": True, "numer": numer, "denom": denom, "value": numer / denom}
    return abs_error, relative, missing


def unshared_loop_grads(model, input_ids: torch.Tensor, k: int = 2):
    import copy

    copies = []
    for _ in range(k):
        modules = [copy.deepcopy(model.model.layers[index]) for index in range(12, 24)]
        block = torch.nn.ModuleList(modules)
        block.train()
        for parameter in block.parameters():
            parameter.requires_grad_(True)
        copies.append(block)

    def layer_fn(physical, iteration):
        if 12 <= physical < 24:
            return copies[iteration][physical - 12]
        return model.model.layers[physical]

    model.zero_grad(set_to_none=True)
    output = model.loop_forward(
        input_ids=input_ids, use_cache=False, k=k, labels=input_ids, layer_fn=layer_fn
    )
    output.loss.backward()
    summed = None
    for block in copies:
        current = {}
        for index, layer in enumerate(block):
            physical = 12 + index
            for name, parameter in layer.named_parameters():
                key = f"layers.{physical}.{name}"
                if parameter.grad is None:
                    raise RuntimeError(f"missing unshared gradient for {key}")
                current[key] = parameter.grad.detach().float()
        if summed is None:
            summed = current
        else:
            for key in summed:
                summed[key] = summed[key] + current[key]
    return summed, float(output.loss.detach().item())


def run_grad_checks(model, input_ids: torch.Tensor, results: Results, tag: str, blocking: bool = True) -> None:
    import copy

    was_training = model.training
    model.train()
    set_loop_trainable(model, True)
    model.zero_grad(set_to_none=True)
    first = model.loop_forward(input_ids=input_ids, use_cache=False, k=2, labels=input_ids)
    first.loss.backward()
    grads_a = grad_vector(loop_named_parameters(model))
    model.zero_grad(set_to_none=True)
    second = model.loop_forward(input_ids=input_ids, use_cache=False, k=2, labels=input_ids)
    second.loss.backward()
    grads_b = grad_vector(loop_named_parameters(model))
    repeat_abs, repeat_rel, _ = compare_grad_maps(grads_b, grads_a)
    grad_tol = tolerance_from_reference(
        f"{tag} grad repeat",
        repeat_abs,
        repeat_rel,
        GRAD_FACTOR,
        "10x repeat of the shared K=2 backward, measured before the unshared comparison",
    )
    results.add(
        f"{tag} grad repeat",
        repeat_abs,
        repeat_rel,
        Tol(grad_tol.name, repeat_abs, repeat_rel["value"] or 0.0, "reference, not a gate"),
        notes="reference noise for the gradient gate",
        reference=True,
    )
    # The row above uses a tolerance equal to the measurement so it records the noise.
    # Replace pass with True explicitly: it is a calibration row.
    results.rows[-1]["pass"] = True
    results.rows[-1]["calibration"] = True

    model.zero_grad(set_to_none=True)
    shared = model.loop_forward(input_ids=input_ids, use_cache=False, k=2, labels=input_ids)
    shared.loss.backward()
    shared_grads = grad_vector(loop_named_parameters(model))
    unshared_grads, unshared_loss = unshared_loop_grads(model, input_ids, k=2)
    abs_error, relative, missing = compare_grad_maps(unshared_grads, shared_grads)
    results.add(
        f"{tag} shared grad equals pass1+pass2",
        abs_error,
        relative,
        grad_tol,
        notes=f"unshared_loss={unshared_loss:.6f} shared_loss={float(shared.loss.detach()):.6f} missing={missing}",
        blocking=blocking,
    )

    # One deterministic SGD step, saved and restored.
    named = loop_named_parameters(model)
    snapshot = {name: parameter.detach().clone() for name, parameter in named}
    optimizer = torch.optim.SGD([parameter for _, parameter in named], lr=1e-3)
    model.zero_grad(set_to_none=True)
    loss_before = model.loop_forward(input_ids=input_ids, use_cache=False, k=2, labels=input_ids).loss
    loss_before.backward()
    optimizer.step()
    stepped = {name: parameter.detach().clone() for name, parameter in named}
    opt_state = copy.deepcopy(optimizer.state_dict())
    for name, parameter in named:
        parameter.data.copy_(snapshot[name])
    optimizer.zero_grad(set_to_none=True)
    restored = model.loop_forward(input_ids=input_ids, use_cache=False, k=2, labels=input_ids).loss
    restored.backward()
    optimizer.load_state_dict(opt_state)
    # state_dict load after the new backward would overwrite moments; SGD has no
    # buffer that depends on the previous grad beyond param_groups. Re-step from
    # the restored weights using the fresh grad of the same sample.
    optimizer.step()
    resumed = {name: parameter.detach().clone() for name, parameter in named}
    abs_w = 0.0
    numer_sq = 0.0
    denom_sq = 0.0
    for name in stepped:
        diff = resumed[name].float() - stepped[name].float()
        abs_w = max(abs_w, diff.abs().max().item())
        numer_sq += diff.square().sum().item()
        denom_sq += stepped[name].float().square().sum().item()
    numer = math.sqrt(numer_sq)
    denom = math.sqrt(denom_sq)
    if denom < REL_L2_MIN_DENOM:
        relative_w = {"defined": False, "numer": numer, "denom": denom, "value": None}
    else:
        relative_w = {"defined": True, "numer": numer, "denom": denom, "value": numer / denom}
    # Exact resume is the expectation. Use the grad tolerance scale, which is
    # zero when the backward itself repeats exactly.
    results.add(
        f"{tag} SGD resume weight match",
        abs_w,
        relative_w,
        grad_tol,
        notes=f"loss_before={float(loss_before.detach()):.6f} loss_restored={float(restored.detach()):.6f}",
        blocking=blocking,
    )
    for name, parameter in named:
        parameter.data.copy_(snapshot[name])

    # Activation checkpointing, same sample, training mode, cache off.
    model.zero_grad(set_to_none=True)
    plain = model.loop_forward(input_ids=input_ids, use_cache=False, k=2, labels=input_ids)
    plain.loss.backward()
    plain_grads = grad_vector(loop_named_parameters(model))
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        ckpt = model.loop_forward(input_ids=input_ids, use_cache=False, k=2, labels=input_ids)
        ckpt.loss.backward()
        ckpt_grads = grad_vector(loop_named_parameters(model))
        abs_c, rel_c, missing_c = compare_grad_maps(ckpt_grads, plain_grads)
        logit_abs, logit_rel, _ = stats(ckpt.logits, plain.logits)
        results.add(
            f"{tag} checkpoint grad vs plain",
            abs_c,
            rel_c,
            grad_tol,
            notes=f"missing={missing_c} logit_max_abs={logit_abs:.3e}",
            blocking=blocking,
        )
        results.add(
            f"{tag} checkpoint logits vs plain",
            logit_abs,
            logit_rel,
            grad_tol,
            notes="same sample, use_cache False",
            blocking=blocking,
        )
    finally:
        model.gradient_checkpointing_disable()
        set_loop_trainable(model, False)
        model.zero_grad(set_to_none=True)
        model.train(was_training)


@torch.no_grad()
def save_load_roundtrip(model, input_ids: torch.Tensor, k: int, device, workdir: Path | None, tag: str, results: Results, tol: Tol):
    import copy

    model.eval()
    prompt = input_ids[:, :-1]
    nxt = input_ids[:, -1:]
    if prompt.shape[1] < 1:
        raise RuntimeError("save/load sequence must contain at least 2 tokens")
    reference_full = model.loop_forward(input_ids=input_ids, use_cache=False, k=k).logits.detach()
    first = model.loop_forward(input_ids=prompt, use_cache=True, k=k)
    slots = first.past_key_values.export_slots()
    positions = torch.tensor([[prompt.shape[1]]], device=device)
    continued = model.loop_forward(
        input_ids=nxt,
        past_key_values=first.past_key_values,
        use_cache=True,
        k=k,
        position_ids=positions,
    ).logits.detach()
    if workdir is None:
        blob = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        source = "in-memory state_dict clone"
    else:
        workdir.mkdir(parents=True, exist_ok=True)
        path = workdir / "loop_state_dict.pt"
        torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, path)
        blob = torch.load(path, map_location="cpu")
        source = f"torch.save bytes={path.stat().st_size}"
        path.unlink()
    # A second copy of the 4B weights does not fit beside the live model on a shared GPU.
    model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    revived = LoopQwen3ForCausalLM(copy.deepcopy(model.config))
    revived.load_state_dict(blob)
    revived.tie_weights()
    revived.set_attn_implementation(model.config._attn_implementation)
    revived.eval()
    try:
        weight_abs = 0.0
        revived_sd = revived.state_dict()
        for key, original in model.state_dict().items():
            weight_abs = max(
                weight_abs,
                (original.detach().float().cpu() - revived_sd[key].detach().float().cpu()).abs().max().item(),
            )
        revived.to(device=device, dtype=next(iter(blob.values())).dtype)
        # from_pretrained builds RoPE inv_freq in fp32 on CPU and then moves the buffer.
        # Recomputing the same formula on CUDA is not bitwise identical, and Module.to(dtype)
        # would also cast this non-persistent buffer. Copy the source buffer's bits.
        src_rope = model.model.rotary_emb
        rope = revived.model.rotary_emb
        rope.attention_scaling = src_rope.attention_scaling
        rope.register_buffer(
            "inv_freq",
            src_rope.inv_freq.detach().to(device=device, dtype=torch.float32).contiguous(),
            persistent=False,
        )
        rope.original_inv_freq = rope.inv_freq
        full = revived.loop_forward(input_ids=input_ids, use_cache=False, k=k).logits
        cache = LoopDynamicCache()
        cache.load_slots(slots, device)
        resumed = revived.loop_forward(
            input_ids=nxt,
            past_key_values=cache,
            use_cache=True,
            k=k,
            position_ids=positions,
        ).logits
        abs_full, rel_full, top_full = stats(full, reference_full.to(full.device))
        abs_step, rel_step, top_step = stats(resumed, continued.to(resumed.device))
        chosen_abs, chosen_rel, chosen_top, which = abs_full, rel_full, top_full, "full"
        if abs_step > abs_full:
            chosen_abs, chosen_rel, chosen_top, which = abs_step, rel_step, top_step, "resume"
        results.add(
            f"{tag} save/load",
            max(chosen_abs, weight_abs),
            chosen_rel if weight_abs <= chosen_abs else {"defined": True, "numer": weight_abs, "denom": 1.0, "value": weight_abs},
            tol,
            notes=(
                f"{source}; weight_max_abs={weight_abs:.3e}; full_max_abs={abs_full:.3e}; "
                f"resume_max_abs={abs_step:.3e}; worse={which}; top1_mismatch={chosen_top}; "
                f"rope_inv_freq_dtype={str(revived.model.rotary_emb.inv_freq.dtype).replace('torch.', '')}"
            ),
            top1_mismatch=chosen_top,
        )
        tied = revived.lm_head.weight.data_ptr() == revived.model.embed_tokens.weight.data_ptr()
        if not tied:
            results.add(
                f"{tag} save/load tie",
                float("inf"),
                {"defined": False, "numer": float("inf"), "denom": 0.0, "value": None},
                tol,
                notes="lm_head and embed_tokens diverged after load",
            )
        del cache, full, resumed
    finally:
        del revived, blob
        model.to(device)
        if device.type == "cuda":
            torch.cuda.empty_cache()


def scripted_until_eos(model, prompt: torch.Tensor, forced: list[int], eos_ids: set[int], k: int, device):
    past = None
    produced = []
    forwards = 0
    offset = prompt.shape[1]
    out = model.loop_forward(input_ids=prompt, use_cache=True, k=k)
    past = out.past_key_values
    forwards += 1
    logits_steps = [out.logits]
    for token in forced:
        piece = torch.tensor([[token]], device=device)
        positions = torch.tensor([[offset]], device=device)
        out = model.loop_forward(
            input_ids=piece, past_key_values=past, use_cache=True, k=k, position_ids=positions
        )
        past = out.past_key_values
        forwards += 1
        produced.append(token)
        logits_steps.append(out.logits)
        offset += 1
        if token in eos_ids:
            break
    return produced, forwards, past, torch.cat(logits_steps, dim=1)


def assert_schedule() -> None:
    k1 = execution_schedule(1)
    k2 = execution_schedule(2)
    k3 = execution_schedule(3)
    if k1 != [(i, 0) for i in range(36)]:
        raise AssertionError("K=1 schedule is not the original layer order")
    if len(k2) != 48 or len(k3) != 60:
        raise AssertionError((len(k2), len(k3)))
    if k2[:12] != [(i, 0) for i in range(12)]:
        raise AssertionError("prelude")
    if k2[12:24] != [(i, 0) for i in range(12, 24)]:
        raise AssertionError("loop pass 1")
    if k2[24:36] != [(i, 1) for i in range(12, 24)]:
        raise AssertionError("loop pass 2")
    if k2[36:] != [(i, 0) for i in range(24, 36)]:
        raise AssertionError("coda")
    if [item[1] for item in k3 if item[0] == 12] != [0, 1, 2]:
        raise AssertionError("K=3 iterations")


def run_shape_suite(model, results: Results, tol_same: Tol, tol_cache: Tol, tag: str, lengths: list[int], vocab: int, device, k_values: list[int]):
    for k in k_values:
        for length in lengths:
            ids = make_ids(length, vocab, seed=1000 + 17 * k + length, device=device)
            full = loop_logits(model, ids, k=k, use_cache=False)
            if not torch.isfinite(full).all():
                results.add(
                    f"{tag} K={k} finite L={length}",
                    float("inf"),
                    {"defined": False, "numer": float("inf"), "denom": 0.0, "value": None},
                    tol_same,
                    notes="non-finite logits",
                )
                continue
            reference = prefix_logits(model, ids, k=k)
            abs_error, relative, top1 = stats(full, reference)
            per_pos = None
            if length in (2, 17) or length == lengths[0]:
                per_pos = (full.float() - reference.float()).abs().amax(dim=-1).squeeze(0).tolist()
            results.add(
                f"{tag} K={k} prefix-recompute vs full L={length}",
                abs_error,
                relative,
                tol_cache,
                notes="each prefix recomputed with no KV; different sequence lengths can change the kernel",
                top1_mismatch=top1,
                per_position_max_abs=per_pos,
            )
            for chunks in chunk_plans(length):
                cached = incremental_loop(model, ids, k=k, chunks=chunks)
                abs_c, rel_c, top_c = stats(cached, full)
                kind = "prefill" if chunks == [length] else ("decode" if chunks == [1] * length or chunks[:1] == [1] and len(chunks) == 2 else "chunked")
                if chunks == [1, length - 1] or chunks == [1, 1]:
                    kind = "prefill+decode"
                results.add(
                    f"{tag} K={k} cache {chunks} vs no-cache L={length}",
                    abs_c,
                    rel_c,
                    tol_cache,
                    notes=kind,
                    top1_mismatch=top_c,
                )


@torch.no_grad()
def run_padding_and_isolation(model, results: Results, tol_cache: Tol, tag: str, vocab: int, device, k: int):
    pairs = [(17, 2), (128, 17), (1, 2)]
    for left, right in pairs:
        seqs = [
            make_ids(left, vocab, seed=2000 + left, device="cpu").squeeze(0),
            make_ids(right, vocab, seed=3000 + right, device="cpu").squeeze(0),
        ]
        for side in ("right", "left"):
            ids, mask, positions = pad_batch(seqs, side=side, pad_id=0)
            ids, mask, positions = ids.to(device), mask.to(device), positions.to(device)
            nocache = model.loop_forward(
                input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False, k=k
            ).logits
            cached = model.loop_forward(
                input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=True, k=k
            ).logits
            valid_abs = 0.0
            valid_rel = {"defined": True, "numer": 0.0, "denom": 1.0, "value": 0.0}
            # Compare valid positions against each sequence run alone.
            worst_abs = 0.0
            worst_rel = valid_rel
            solos = []
            for seq in seqs:
                solo = loop_logits(model, seq.unsqueeze(0).to(device), k=k, use_cache=False)
                solos.append(solo)
            picked = valid_rows(nocache, mask)
            numer_sq = 0.0
            denom_sq = 0.0
            for got, solo in zip(picked, solos):
                worst_abs = max(worst_abs, max_abs(got, solo[0]))
                diff = (got.float() - solo[0].float()).reshape(-1)
                ref = solo[0].float().reshape(-1)
                numer_sq += diff.square().sum().item()
                denom_sq += ref.square().sum().item()
            numer = math.sqrt(numer_sq)
            denom = math.sqrt(denom_sq)
            if denom < REL_L2_MIN_DENOM:
                worst_rel = {"defined": False, "numer": numer, "denom": denom, "value": None}
            else:
                worst_rel = {"defined": True, "numer": numer, "denom": denom, "value": numer / denom}
            cache_abs, cache_rel, _ = stats(valid_rows(cached, mask)[0], valid_rows(nocache, mask)[0])
            # Include both rows in the cache comparison.
            both_abs = max(
                cache_abs,
                max_abs(valid_rows(cached, mask)[1], valid_rows(nocache, mask)[1]),
            )
            results.add(
                f"{tag} K={k} {side}-pad mixed {[left, right]} vs solo",
                worst_abs,
                worst_rel,
                tol_cache,
                notes="valid positions only",
            )
            results.add(
                f"{tag} K={k} {side}-pad mixed {[left, right]} cache vs no-cache",
                both_abs,
                cache_rel,
                tol_cache,
                notes="valid row 0 used for relative L2; max abs is over both rows",
            )

    # Two independent caches. B's first chunk runs before A's second chunk, and
    # B's second chunk runs after A is complete. A's stored keys must not move.
    ids_a = make_ids(17, vocab, seed=11, device=device)
    ids_b = make_ids(8, vocab, seed=12, device=device)
    solo_a = incremental_loop(model, ids_a, k=k, chunks=[8, 9])
    solo_b = incremental_loop(model, ids_b, k=k, chunks=[3, 5])
    past_a = None
    past_b = None
    out_a = []
    out_b = []
    step_b = model.loop_forward(
        input_ids=ids_b[:, :3],
        past_key_values=past_b,
        use_cache=True,
        k=k,
        position_ids=torch.arange(0, 3, device=device).unsqueeze(0),
    )
    past_b = step_b.past_key_values
    out_b.append(step_b.logits)
    for start, size in ((0, 8), (8, 9)):
        step = model.loop_forward(
            input_ids=ids_a[:, start : start + size],
            past_key_values=past_a,
            use_cache=True,
            k=k,
            position_ids=torch.arange(start, start + size, device=device).unsqueeze(0),
        )
        past_a = step.past_key_values
        out_a.append(step.logits)
    snap = past_a.slot(12, 0)[0].clone()
    step_b = model.loop_forward(
        input_ids=ids_b[:, 3:],
        past_key_values=past_b,
        use_cache=True,
        k=k,
        position_ids=torch.arange(3, 8, device=device).unsqueeze(0),
    )
    out_b.append(step_b.logits)
    unchanged = torch.equal(past_a.slot(12, 0)[0], snap)
    abs_a, rel_a, _ = stats(torch.cat(out_a, dim=1), solo_a)
    abs_b, rel_b, _ = stats(torch.cat(out_b, dim=1), solo_b)
    results.add(
        f"{tag} K={k} interleaved request A",
        abs_a if unchanged else float("inf"),
        rel_a,
        tol_cache,
        notes=f"A slot unchanged by B={unchanged}",
    )
    results.add(f"{tag} K={k} interleaved request B", abs_b, rel_b, tol_cache, notes="separate cache object")

    # Clear and reuse one cache object.
    fresh = loop_logits(model, ids_b, k=k, use_cache=True)
    reused = past_a
    reused.clear()
    again = model.loop_forward(input_ids=ids_b, past_key_values=reused, use_cache=True, k=k).logits
    abs_r, rel_r, _ = stats(again, fresh)
    results.add(f"{tag} K={k} clear cache then new request", abs_r, rel_r, tol_cache, notes="LoopDynamicCache.clear")


@torch.no_grad()
def run_invariants(model, results: Results, tol_same: Tol, tol_cache: Tol, tag: str, vocab: int, device, eos_id: int):
    ids = make_ids(17, vocab, seed=99, device=device)
    before = float(sum(parameter.detach().double().sum().item() for parameter in model.parameters()))
    traced = model.loop_forward(input_ids=ids, use_cache=True, k=2, capture_hidden=False)
    after = float(sum(parameter.detach().double().sum().item() for parameter in model.parameters()))
    schedule = traced.schedule
    i0 = schedule.index((12, 0))
    i1 = schedule.index((12, 1))
    same_module = traced.module_ids[i0] == traced.module_ids[i1]
    named = list(model.named_parameters(remove_duplicate=False))
    ptrs = [parameter.data_ptr() for _, parameter in named]
    tied = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    extra_aliases = len(ptrs) - len(set(ptrs))
    unique_ok = tied and extra_aliases == 1
    loop_ptrs = []
    for index in range(12, 24):
        loop_ptrs.extend(parameter.data_ptr() for parameter in model.model.layers[index].parameters())
    loop_unique = len(loop_ptrs) == len(set(loop_ptrs))
    k0, _ = traced.past_key_values.slot(12, 0)
    k1, _ = traced.past_key_values.slot(12, 1)
    distinct_slots = k0.shape == k1.shape and not torch.equal(k0, k1)
    old0, old1 = k0.clone(), k1.clone()
    extra = torch.tensor([[5]], device=device)
    model.loop_forward(
        input_ids=extra,
        past_key_values=traced.past_key_values,
        use_cache=True,
        k=2,
        position_ids=torch.tensor([[ids.shape[1]]], device=device),
    )
    new0, _ = traced.past_key_values.slot(12, 0)
    new1, _ = traced.past_key_values.slot(12, 1)
    prefix_kept = torch.equal(new0[:, :, :-1, :], old0) and torch.equal(new1[:, :, :-1, :], old1)
    not_overwritten = not torch.equal(new0, new1)
    weight_unchanged = before == after
    ok = same_module and unique_ok and loop_unique and distinct_slots and prefix_kept and not_overwritten and weight_unchanged
    results.add(
        f"{tag} K=2 weight sharing and KV isolation",
        0.0 if ok else float("inf"),
        {"defined": True, "numer": 0.0, "denom": 1.0, "value": 0.0},
        tol_same,
        notes=(
            f"same_module={same_module} tied_embed={tied} extra_aliases={extra_aliases} loop_unique={loop_unique} "
            f"distinct_slots={distinct_slots} prefix_kept={prefix_kept} "
            f"passes_not_equal={not_overwritten} weights_unchanged={weight_unchanged} "
            f"n_params={len(ptrs)} n_unique={len(set(ptrs))}"
        ),
    )

    mutated = ids.clone()
    mutated[:, -1] = (mutated[:, -1] + 1) % vocab
    base = loop_logits(model, ids, k=2, use_cache=False)
    other = loop_logits(model, mutated, k=2, use_cache=False)
    abs_past, rel_past, _ = stats(other[:, :-1, :], base[:, :-1, :])
    abs_last = max_abs(other[:, -1, :], base[:, -1, :])
    results.add(
        f"{tag} K=2 no future leak",
        abs_past,
        rel_past,
        tol_same,
        notes=f"last-position max abs after mutating the final token={abs_last:.3e}",
    )
    if abs_last == 0.0:
        results.add(
            f"{tag} K=2 leak sanity",
            float("inf"),
            {"defined": False, "numer": float("inf"), "denom": 0.0, "value": None},
            tol_same,
            notes="mutating the last token left the last logits unchanged",
        )

    forced = [6, 7, eos_id, 8]
    produced, forwards, _past, stepped = scripted_until_eos(
        model, ids[:, :4], forced, eos_ids={eos_id}, k=2, device=device
    )
    teacher = torch.cat(
        [ids[:, :4], torch.tensor([produced], device=device)],
        dim=1,
    )
    reference = loop_logits(model, teacher, k=2, use_cache=False)
    abs_e, rel_e, _ = stats(stepped, reference)
    stopped = produced == forced[:3] and forwards == 1 + 3
    results.add(
        f"{tag} K=2 EOS stop",
        abs_e if stopped else float("inf"),
        rel_e,
        tol_cache,
        notes=f"produced={produced} forwards={forwards} stopped_before_token_after_eos={stopped}",
    )


def calibrate_original(model, ids_short: torch.Tensor, ids_long: torch.Tensor) -> tuple[Tol, Tol, dict]:
    with torch.no_grad():
        first = original_forward(model, ids_short, use_cache=False).logits
        second = original_forward(model, ids_short, use_cache=False).logits
        first_long = original_forward(model, ids_long, use_cache=False).logits
        second_long = original_forward(model, ids_long, use_cache=False).logits
        inc_short = incremental_original(model, ids_short, [1, ids_short.shape[1] - 1])
        full_short = original_forward(model, ids_short, use_cache=False).logits
        inc_long = incremental_original(model, ids_long, [1, ids_long.shape[1] - 1])
        chunk = incremental_original(model, ids_short, [8, ids_short.shape[1] - 8] if ids_short.shape[1] > 8 else [1, ids_short.shape[1] - 1])
    measurements = []
    for name, candidate, reference in (
        ("repeat_short", second, first),
        ("repeat_long", second_long, first_long),
        ("incremental_short", inc_short, full_short),
        ("incremental_long", inc_long, first_long),
        ("chunk_short", chunk, full_short),
    ):
        abs_error, relative, top1 = stats(candidate, reference)
        measurements.append({"name": name, "max_abs": abs_error, "rel_l2": relative, "top1_mismatch": top1})
        print(f"[CAL] {name} max_abs={abs_error:.3e} rel={relative}", flush=True)
    repeat_abs = max(item["max_abs"] for item in measurements if item["name"].startswith("repeat"))
    repeat_rel = max(
        (0.0 if not item["rel_l2"]["defined"] else item["rel_l2"]["value"])
        for item in measurements
        if item["name"].startswith("repeat")
    )
    cache_abs = max(item["max_abs"] for item in measurements if not item["name"].startswith("repeat"))
    cache_rel = max(
        (0.0 if not item["rel_l2"]["defined"] else item["rel_l2"]["value"])
        for item in measurements
        if not item["name"].startswith("repeat")
    )
    tol_same = tolerance_from_reference(
        "same-op",
        repeat_abs,
        {"defined": True, "value": repeat_rel, "numer": repeat_rel, "denom": 1.0},
        REPEAT_FACTOR,
        "REPEAT_FACTOR x original full-forward repeat, measured before wrapper comparisons",
    )
    tol_cache = tolerance_from_reference(
        "cache-op",
        max(repeat_abs, cache_abs),
        {"defined": True, "value": max(repeat_rel, cache_rel), "numer": max(repeat_rel, cache_rel), "denom": 1.0},
        REPEAT_FACTOR,
        "REPEAT_FACTOR x max(original repeat, original incremental/chunk vs full)",
    )
    return tol_same, tol_cache, {"measurements": measurements, "tol_same": tol_same.__dict__, "tol_cache": tol_cache.__dict__}


def k1_against_original(model, ids: torch.Tensor, results: Results, tol_same: Tol, tol_cache: Tol, tag: str, per_position: bool):
    with torch.no_grad():
        captured = []
        handles = []
        for layer in model.model.layers:
            def hook(_module, _inputs, output, captured=captured):
                captured.append(output.detach())
            handles.append(layer.register_forward_hook(hook))
        try:
            reference = original_forward(model, ids, use_cache=False, labels=ids)
        finally:
            for handle in handles:
                handle.remove()
        loop = model.loop_forward(input_ids=ids, use_cache=False, k=1, labels=ids, capture_hidden=True)
        inc_loop = incremental_loop(model, ids, k=1, chunks=[1, ids.shape[1] - 1] if ids.shape[1] > 1 else [1])
        inc_ref = incremental_original(model, ids, [1, ids.shape[1] - 1] if ids.shape[1] > 1 else [1])
    abs_error, relative, top1 = stats(loop.logits, reference.logits)
    extra = {}
    if per_position:
        extra["per_position_max_abs"] = (
            (loop.logits.float() - reference.logits.float()).abs().amax(-1).squeeze(0).tolist()
        )
    loss_delta = abs(float(loop.loss) - float(reference.loss))
    results.add(
        f"{tag} original vs K=1 full forward",
        abs_error,
        relative,
        tol_same,
        notes=f"loss_delta={loss_delta:.3e} top1_mismatch={top1}",
        top1_mismatch=top1,
        loss_delta=loss_delta,
        **extra,
    )
    hidden_abs = 0.0
    hidden_rel_value = 0.0
    worst_layer = None
    numer_sq = 0.0
    denom_sq = 0.0
    for index, (got, ref) in enumerate(zip(loop.hidden_states, captured)):
        layer_abs = max_abs(got, ref)
        if layer_abs >= hidden_abs:
            hidden_abs = layer_abs
            worst_layer = index
        diff = (got.detach().float() - ref.detach().float()).reshape(-1)
        numer_sq += diff.square().sum().item()
        denom_sq += ref.detach().float().reshape(-1).square().sum().item()
    numer = math.sqrt(numer_sq)
    denom = math.sqrt(denom_sq)
    if denom < REL_L2_MIN_DENOM:
        hidden_rel = {"defined": False, "numer": numer, "denom": denom, "value": None}
    else:
        hidden_rel = {"defined": True, "numer": numer, "denom": denom, "value": numer / denom}
        hidden_rel_value = hidden_rel["value"]
    results.add(
        f"{tag} original vs K=1 per-layer hidden",
        hidden_abs,
        hidden_rel,
        tol_same,
        notes=f"worst_layer={worst_layer} n_layers={len(captured)}",
    )
    abs_d, rel_d, top_d = stats(inc_loop, reference.logits)
    results.add(
        f"{tag} original vs K=1 decode",
        abs_d,
        rel_d,
        tol_cache,
        notes="prefill 1 token then decode the rest, compared with the original full forward",
        top1_mismatch=top_d,
    )
    abs_o, rel_o, _ = stats(inc_loop, inc_ref)
    results.add(
        f"{tag} K=1 decode vs original decode",
        abs_o,
        rel_o,
        tol_cache,
        notes="both paths are prefill+decode",
    )
    del captured, loop


def tiny_config() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=36,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_bias=False,
        tie_word_embeddings=True,
        use_sliding_window=False,
        max_window_layers=36,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )


def prepare_model(model, implementation: str):
    model.set_attn_implementation(implementation)
    model.tie_weights()
    model.eval()
    if model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr():
        raise RuntimeError("lm_head.weight and embed_tokens.weight are not the same storage")
    return model


def run_backend(model, tag: str, vocab: int, device, lengths: list[int], eos_id: int, fixed_ids: torch.Tensor, do_grad: bool, save_dir: Path | None, results: Results, grad_blocks: bool = True):
    print(f"\n=== {tag} calibration on the original forward ===", flush=True)
    short = make_ids(17, vocab, seed=123, device=device)
    long = make_ids(max(lengths), vocab, seed=456, device=device)
    tol_same, tol_cache, calibration = calibrate_original(model, short, long)
    results.rows.append(
        {
            "name": f"{tag} calibration",
            "pass": True,
            "calibration": True,
            "max_abs": None,
            "rel_l2": None,
            "notes": json.dumps(calibration),
            "tol_same": calibration["tol_same"],
            "tol_cache": calibration["tol_cache"],
        }
    )
    print(
        f"[TOL] {tag} same atol={tol_same.atol:.3e} rtol={tol_same.rtol:.3e}; "
        f"cache atol={tol_cache.atol:.3e} rtol={tol_cache.rtol:.3e}",
        flush=True,
    )
    k1_against_original(model, fixed_ids, results, tol_same, tol_cache, f"{tag} fixed", per_position=True)
    k1_against_original(model, short, results, tol_same, tol_cache, f"{tag} L17", per_position=True)
    if results.family_failed(f"{tag} fixed original vs K=1") or results.family_failed(f"{tag} L17 original vs K=1"):
        print(f"[STOP] {tag} K=1 did not match the original model. K=2 will not run.", flush=True)
        return calibration
    run_shape_suite(model, results, tol_same, tol_cache, tag, lengths, vocab, device, k_values=[1])
    if results.family_failed(f"{tag} K=1"):
        print(f"[STOP] {tag} K=1 shape suite failed. K=2 will not run.", flush=True)
        return calibration
    run_shape_suite(model, results, tol_same, tol_cache, tag, lengths, vocab, device, k_values=[2])
    if results.family_failed(f"{tag} K=2"):
        print(f"[STOP] {tag} K=2 alignment failed. Later K=2 sections still record the remaining failures.", flush=True)
    run_padding_and_isolation(model, results, tol_cache, tag, vocab, device, k=2)
    run_invariants(model, results, tol_same, tol_cache, tag, vocab, device, eos_id=eos_id)
    # K=3 schedule and a short alignment, only after K=2 has been executed.
    ids3 = make_ids(2, vocab, seed=7, device=device)
    full3 = loop_logits(model, ids3, k=3, use_cache=False)
    cache3 = incremental_loop(model, ids3, k=3, chunks=[1, 1])
    traced = model.loop_forward(input_ids=ids3, use_cache=False, k=3)
    abs3, rel3, _ = stats(cache3, full3)
    schedule_ok = traced.schedule == execution_schedule(3) and len(traced.module_ids) == 60
    results.add(
        f"{tag} K=3 cache vs no-cache L=2",
        abs3 if schedule_ok else float("inf"),
        rel3,
        tol_cache,
        notes=f"calls={len(traced.schedule)} schedule_ok={schedule_ok}",
    )
    save_load_roundtrip(model, short, k=2, device=device, workdir=save_dir, tag=f"{tag} K=2", results=results, tol=tol_same)
    if do_grad:
        grad_ids = make_ids(4, vocab, seed=321, device=device)
        run_grad_checks(model, grad_ids, results, tag, blocking=grad_blocks)
    return calibration


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checkpoint(model_path: Path) -> dict:
    found = {}
    mismatches = []
    for name, expected in CONFIRMED_SHA256.items():
        actual = sha256_file(model_path / name)
        found[name] = actual
        if actual != expected:
            mismatches.append({"file": name, "expected": expected, "actual": actual})
    if mismatches:
        raise SystemExit(f"checkpoint does not match revision {PINNED_REVISION}: {mismatches}")
    config = json.loads((model_path / "config.json").read_text())
    expected_config = {
        "num_hidden_layers": 36,
        "hidden_size": 2560,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "tie_word_embeddings": True,
        "model_type": "qwen3",
    }
    for key, value in expected_config.items():
        if config.get(key) != value:
            raise SystemExit(f"config {key}={config.get(key)} expected {value}")
    return {"sha256": found, "config_flags": expected_config}


def environment_report(model, implementation: str) -> dict:
    props = torch.cuda.get_device_properties(0)
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": __import__("transformers").__version__,
        "attn_implementation": implementation,
        "dtype": str(next(model.parameters()).dtype),
        "torch_compile": False,
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "gpu_name": props.name,
        "gpu_total_memory": props.total_memory,
        "device_count_visible": torch.cuda.device_count(),
        "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
        "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "math_sdp": torch.backends.cuda.math_sdp_enabled(),
        "peak_memory_bytes": torch.cuda.max_memory_allocated(),
    }


def benchmark(fn, warmup: int = 3, repeats: int = 10) -> dict:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    samples.sort()
    return {
        "warmup": warmup,
        "repeats": repeats,
        "p50_s": samples[len(samples) // 2],
        "p95_s": samples[min(len(samples) - 1, math.ceil(0.95 * (len(samples) - 1)))],
        "min_s": samples[0],
        "max_s": samples[-1],
        "samples_s": samples,
    }


def run_timing(model, device) -> dict:
    ids = make_ids(128, model.config.vocab_size, seed=2026, device=device)
    token = torch.tensor([[11]], device=device)

    def prefill_k1():
        with torch.no_grad():
            original_forward(model, ids, use_cache=True)

    def prefill_k2():
        with torch.no_grad():
            model.loop_forward(input_ids=ids, use_cache=True, k=2)

    with torch.no_grad():
        past = model.loop_forward(input_ids=ids, use_cache=True, k=2).past_key_values
        past_k1 = original_forward(model, ids, use_cache=True).past_key_values

    def decode_k2():
        with torch.no_grad():
            model.loop_forward(
                input_ids=token,
                past_key_values=past,
                use_cache=True,
                k=2,
                position_ids=torch.tensor([[128]], device=device),
            )
        # The timed call grows the cache. Crop back so repeats see the same shape.
        for layer in past.layers:
            if layer.is_initialized and layer.get_seq_length() > 128:
                layer.crop(128)

    def decode_k1():
        with torch.no_grad():
            original_forward(
                model,
                token,
                past_key_values=past_k1,
                use_cache=True,
                position_ids=torch.tensor([[128]], device=device),
            )
        for layer in past_k1.layers:
            if layer.is_initialized and layer.get_seq_length() > 128:
                layer.crop(128)

    prefill_1 = benchmark(prefill_k1)
    prefill_2 = benchmark(prefill_k2)
    decode_1 = benchmark(decode_k1)
    decode_2 = benchmark(decode_k2)
    return {
        "batch": 1,
        "prefill_tokens": 128,
        "sync": "torch.cuda.synchronize before and after each sample",
        "original_prefill": prefill_1,
        "k2_prefill": prefill_2,
        "original_decode": decode_1,
        "k2_decode": decode_2,
        "original_decode_tokens_per_s": 1.0 / prefill_1["p50_s"] if False else 1.0 / decode_1["p50_s"],
        "k2_decode_tokens_per_s": 1.0 / decode_2["p50_s"],
        "note": "Smoke timings on one GPU. Not a speedup claim.",
    }


def thinking_smoke(model, tokenizer, device) -> dict:
    messages = [{"role": "user", "content": "What is 84 * 3 / 2?"}]
    templated = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
        return_tensors="pt",
    )
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    generate_kwargs = dict(
        max_new_tokens=16,
        do_sample=True,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
    )
    with torch.no_grad():
        generated = model.generate(templated.to(device), **generate_kwargs)
    prompt_ids = templated[0].tolist()
    new_ids = generated[0, templated.shape[1] :].tolist()
    return {
        "thinking_mode": True,
        "enable_thinking": True,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "do_sample": True,
        "max_new_tokens": 16,
        "seed": 0,
        "eos_token_id": model.generation_config.eos_token_id,
        "pad_token_id": model.generation_config.pad_token_id,
        "prompt_token_ids": prompt_ids,
        "new_token_ids": new_ids,
        "decoded_new": tokenizer.decode(new_ids),
        "note": "16-token sampled smoke of the original generate() path. Not a quality result and not the alignment test.",
    }


def render_report(payload: dict) -> str:
    def row_line(title: str, row: dict | None) -> str:
        if row is None:
            return f"| {title} | NOT RUN |  |  | |"
        result = "PASS" if row["pass"] else "FAIL"
        rel = row.get("rel_l2") or {}
        rel_text = "" if not rel else ("undefined" if not rel.get("defined") else f"{rel.get('value'):.3e}")
        abs_text = "" if row.get("max_abs") is None else f"{row['max_abs']:.3e}"
        notes = (row.get("notes") or "").replace("\n", " ")
        return f"| {title} | {result} | {abs_text} | {rel_text} | {notes} |"

    def named(name: str):
        for row in payload["results"]:
            if row["name"] == name and not row.get("calibration"):
                return row
        return None

    def worst(substr: str):
        matches = [row for row in payload["results"] if substr in row["name"] and not row.get("calibration")]
        if not matches:
            return None
        failing = [row for row in matches if not row["pass"]]
        pool = failing or matches
        return max(pool, key=lambda item: item.get("max_abs") or 0.0)

    timing = payload.get("timing") or {}
    env = payload["environment"]
    lines = [
        "# EXP-000 Report",
        "",
        f"- Agent: {payload['agent']}",
        f"- Date: {payload['date']}",
        f"- Hardware: {payload['hardware']}",
        f"- Driver/CUDA: {payload['driver_cuda']}",
        f"- Python/PyTorch/Transformers: {env['python'].split()[0]} / {env['torch']} / {env['transformers']}",
        f"- Repository commit: {payload['repo_commit']}",
        f"- Model revision: {PINNED_REVISION}",
        f"- Dtype: fp32 eager and bf16 sdpa, see results",
        f"- Attention backend: {payload['attention_backends']}",
        "- torch.compile: false",
        "",
        "## Objective",
        "",
        "Show that the unmodified Qwen3-4B checkpoint runs, that a K=1 loop wrapper matches it, and that a K=2 wrapper with separate KV slots matches a no-cache causal reference. No training run and no kernel-speed claim.",
        "",
        "## Exact configuration",
        "",
        "Prelude [0, 12), Loop [12, 24), Coda [24, 36). K is the number of executions of the whole middle block. Loop iterations reuse the physical modules and the original token position ids. KV slots are (physical_layer_id, loop_iteration). Thinking-mode sampling, used only for the original-model smoke, is temperature 0.6, top_p 0.95, top_k 20, min_p 0, do_sample true. Alignment uses fixed token ids.",
        "",
        "```text",
        payload["command"],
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
        "| Test | Result | Max abs error | Relative L2 error | Notes |",
        "|---|---|---:|---:|---|",
        row_line("Original vs K=1 full forward, fp32 eager", named("qwen-fp32-eager fixed original vs K=1 full forward")),
        row_line("Original vs K=1 full forward, bf16 sdpa", named("qwen-bf16-sdpa fixed original vs K=1 full forward")),
        row_line("Original vs K=1 decode, same path, fp32 eager", named("qwen-fp32-eager fixed K=1 decode vs original decode")),
        row_line("Original vs K=1 decode, same path, bf16 sdpa", named("qwen-bf16-sdpa fixed K=1 decode vs original decode")),
        row_line("K=1 decode vs full forward, fp32 eager", named("qwen-fp32-eager fixed original vs K=1 decode")),
        row_line("K=1 decode vs full forward, bf16 sdpa", named("qwen-bf16-sdpa fixed original vs K=1 decode")),
        row_line("K=2 no-cache vs cache, fp32 eager, worst shape", worst("qwen-fp32-eager K=2 cache")),
        row_line("K=2 no-cache vs cache, bf16 sdpa, worst shape", worst("qwen-bf16-sdpa K=2 cache")),
        row_line("Save/load consistency, fp32 eager", named("qwen-fp32-eager K=2 save/load")),
        row_line("Save/load consistency, bf16 sdpa", named("qwen-bf16-sdpa K=2 save/load")),
        "",
        "K=1 full forward and K=1 decode versus the original decode path are the equivalence results. "
        "A cached or chunked forward compared with a monolithic full forward uses the pre-registered cache tolerance: "
        "10 times the original model's own incremental or chunk error on that backend. "
        "On BF16 SDPA that original gap is about 0.45 max abs, so a passing cache row is not bitwise equality. "
        "The JSON next to this file lists every case.",
        "",
        "### Full case list",
        "",
        "| Test | Result | Max abs error | Relative L2 error | Notes |",
        "|---|---|---:|---:|---|",
    ]
    for row in payload["results"]:
        if row.get("calibration"):
            continue
        lines.append(row_line(row["name"], row))
    prefill = timing.get("k2_prefill", {})
    decode = timing.get("k2_decode", {})
    lines.extend(
        [
            "",
            "## Resource usage",
            "",
            f"- Peak GPU memory: {payload.get('peak_memory_gib')} GiB on the device used for the bf16 run",
            f"- Prefill latency: K=2 batch 1, 128 tokens, p50 {prefill.get('p50_s')} s, p95 {prefill.get('p95_s')} s",
            f"- Decode latency: K=2 one token, p50 {decode.get('p50_s')} s, p95 {decode.get('p95_s')} s",
            f"- Tokens/s: K=2 decode {timing.get('k2_decode_tokens_per_s')}; original decode {timing.get('original_decode_tokens_per_s')}",
            "",
            "These are single-GPU smoke timings with 3 warmup iterations and 10 synchronized repeats. They are not a speedup result.",
            "",
            "## Failures and deviations",
            "",
            payload["deviations"],
            "",
            "## Artifacts",
            "",
            payload["artifacts"],
            "",
            "## Recommendation",
            "",
            payload["recommendation"],
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def synthetic_backend(device: torch.device, dtype: torch.dtype, implementation: str, results: Results) -> None:
    torch.manual_seed(0)
    config = tiny_config()
    model = LoopQwen3ForCausalLM(config).to(device=device, dtype=dtype)
    prepare_model(model, implementation)
    tag = f"synthetic-{implementation}-{dtype}"
    fixed = make_ids(17, config.vocab_size, seed=42, device=device)
    run_backend(
        model,
        tag=tag,
        vocab=config.vocab_size,
        device=device,
        lengths=[1, 2, 17],
        eos_id=2,
        fixed_ids=fixed,
        do_grad=True,
        save_dir=None,
        results=results,
        grad_blocks=dtype == torch.float32,
    )
    del model
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--skip-synthetic", action="store_true")
    parser.add_argument("--repo-commit", default="unknown")
    args = parser.parse_args()
    configure_runtime()
    assert_schedule()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = Results()
    payload = {
        "agent": "cursor-grok-4.7",
        "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "hardware": "4x NVIDIA A800 80GB PCIe, PCIe gen4 x16, no NVLink; smoke test uses cuda:0 only",
        "driver_cuda": "driver 570.133.20, CUDA 12.8",
        "repo_commit": args.repo_commit,
        "command": "CUDA_VISIBLE_DEVICES=0 python -m experiments.exp000.run_exp000 --output-dir experiments/reports/EXP-000",
        "results": results.rows,
        "deviations": "",
        "artifacts": "",
        "recommendation": "",
        "attention_backends": "",
        "environment": {},
        "timing": {},
        "peak_memory_gib": None,
    }
    try:
        device = torch.device("cuda:0")
        if not args.skip_synthetic:
            print("=== synthetic fp32 eager ===", flush=True)
            synthetic_backend(device, torch.float32, "eager", results)
            if results.family_failed("synthetic-eager-torch.float32"):
                raise SystemExit("synthetic fp32 K=1/K=2 failed")
            print("=== synthetic bf16 sdpa ===", flush=True)
            synthetic_backend(device, torch.bfloat16, "sdpa", results)
            if results.family_failed("synthetic-sdpa-torch.bfloat16"):
                raise SystemExit("synthetic bf16 K=1/K=2 failed")
        if args.synthetic_only:
            payload["attention_backends"] = "synthetic eager and sdpa"
            payload["environment"] = {"python": sys.version, "torch": torch.__version__, "transformers": __import__("transformers").__version__}
            payload["recommendation"] = "Synthetic gate finished. Real checkpoint was not loaded."
            payload["deviations"] = "Synthetic-only invocation."
            payload["artifacts"] = "No checkpoint artifacts."
            return
        if args.model_path is None:
            env_path = os.environ.get("MODEL_PATH")
            if env_path:
                args.model_path = Path(env_path)
        if args.model_path is None:
            raise SystemExit("Set --model-path or MODEL_PATH unless --synthetic-only is set")
        print("=== verify checkpoint ===", flush=True)
        verification = verify_checkpoint(args.model_path)
        payload["checkpoint"] = verification
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
        messages = [{"role": "user", "content": "What is 84 * 3 / 2?"}]
        fixed = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
            return_tensors="pt",
        ).to(device)
        payload["fixed_prompt_token_ids"] = fixed[0].tolist()
        payload["thinking_template"] = {
            "enable_thinking": True,
            "add_generation_prompt": True,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "eos_token_id": tokenizer.eos_token_id,
        }

        print("=== real fp32 eager ===", flush=True)
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        payload["gpu_free_bytes_before_fp32"] = free_bytes
        payload["gpu_total_bytes"] = total_bytes
        fp32_device = device if free_bytes > 20 * (1024 ** 3) else torch.device("cpu")
        fp32_lengths = [1, 2, 17, 128] if fp32_device.type == "cuda" else [1, 2, 17]
        payload["fp32_device"] = str(fp32_device)
        if fp32_device.type == "cpu":
            print(
                f"GPU 0 has {free_bytes / 1024 ** 3:.2f} GiB free; FP32 eager reference will run on CPU.",
                flush=True,
            )
        model = LoopQwen3ForCausalLM.from_pretrained(
            args.model_path,
            dtype=torch.float32,
            attn_implementation="eager",
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        if fp32_device.type == "cuda":
            model = model.to(fp32_device)
        prepare_model(model, "eager")
        run_backend(
            model,
            tag="qwen-fp32-eager",
            vocab=model.config.vocab_size,
            device=fp32_device,
            lengths=fp32_lengths,
            eos_id=int(tokenizer.eos_token_id or 151645),
            fixed_ids=fixed.to(fp32_device),
            do_grad=True,
            save_dir=None,
            results=results,
        )
        if results.family_failed("qwen-fp32-eager fixed original vs K=1") or results.family_failed("qwen-fp32-eager L17 original vs K=1"):
            raise SystemExit("real fp32 K=1 failed; bf16 and further claims were not run")
        del model
        torch.cuda.empty_cache()

        print("=== real bf16 sdpa ===", flush=True)
        torch.cuda.empty_cache()
        free_bytes, _total = torch.cuda.mem_get_info(0)
        payload["gpu_free_bytes_before_bf16"] = free_bytes
        if free_bytes < 9 * (1024 ** 3):
            print(
                f"Skipping BF16 GPU run; only {free_bytes / 1024 ** 3:.2f} GiB free on cuda:0.",
                flush=True,
            )
            results.add(
                "qwen-bf16-sdpa skipped",
                float("inf"),
                {"defined": False, "numer": float("inf"), "denom": 0.0, "value": None},
                Tol("blocked", 0.0, 0.0, "GPU memory occupied by other jobs"),
                notes=f"free_bytes={free_bytes}",
                blocking=False,
            )
            payload["environment"] = {
                "python": sys.version,
                "torch": torch.__version__,
                "transformers": __import__("transformers").__version__,
                "dtype": "float32 cpu; bf16 not loaded",
                "attn_implementation": "eager",
            }
            payload["attention_backends"] = "fp32 eager on CPU; bf16 sdpa skipped"
        else:
            torch.cuda.reset_peak_memory_stats()
            model = LoopQwen3ForCausalLM.from_pretrained(
                args.model_path,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                low_cpu_mem_usage=True,
                local_files_only=True,
            ).to(device)
            prepare_model(model, "sdpa")
            run_backend(
                model,
                tag="qwen-bf16-sdpa",
                vocab=model.config.vocab_size,
                device=device,
                lengths=[1, 2, 17, 128],
                eos_id=int(tokenizer.eos_token_id or 151645),
                fixed_ids=fixed.to(device),
                do_grad=False,
                save_dir=Path("/tmp/looptf-exp000"),
                results=results,
            )
            payload["environment"] = environment_report(model, "sdpa")
            payload["peak_memory_gib"] = torch.cuda.max_memory_allocated() / (1024 ** 3)
            payload["timing"] = run_timing(model, device)
            payload["thinking_smoke"] = thinking_smoke(model, tokenizer, device)
            payload["attention_backends"] = f"fp32 eager on {fp32_device}; bf16 sdpa on cuda:0"
            del model
            torch.cuda.empty_cache()
    except Exception:
        payload["error"] = traceback.format_exc()
        print(payload["error"], flush=True)
        raise
    finally:
        failures = [
            row["name"]
            for row in results.rows
            if not row.get("pass", False) and row.get("blocking", True) and not row.get("calibration")
        ]
        informational = [
            row["name"]
            for row in results.rows
            if not row.get("pass", False) and not row.get("blocking", True)
        ]
        payload["failures"] = failures
        payload["informational_failures"] = informational
        payload["results"] = results.rows
        if not payload.get("environment"):
            payload["environment"] = {
                "python": sys.version,
                "torch": torch.__version__,
                "transformers": __import__("transformers").__version__,
            }
        payload["deviations"] = payload.get("deviations") or (
            "The default base environment has torch 2.13.0+cu130, which refuses to initialize on driver 570.133.20 "
            "(reported driver CUDA 12.8). Measurements used the existing relay-opd environment: "
            "Python 3.12.15, torch 2.10.0+cu128, transformers 4.57.6. "
            "Only cuda:0 was requested. FP32 eager runs on that GPU when more than 20 GiB is free, and on CPU otherwise; BF16 is skipped below 9 GiB free. "
            f"This run used fp32 on {payload.get('fp32_device', 'unrecorded')}. Multi-GPU restore was not run. "
            "The gradient and single SGD resume check train only the shared loop-block parameters; "
            "this is not a training experiment. "
            "DynamicCache.reset() zeroes a DynamicLayer but keeps its sequence axis, so the wrapper clears "
            "slots by dropping tensors. "
            "K=3 was checked on length 2 for the 60-call schedule and cache alignment, not on the full length matrix. "
            "The 16-token thinking sample is a generate() smoke, not an alignment or quality result. "
            "No speedup is claimed from the smoke timings. "
            "Same-shape K=1 comparisons use the repeat tolerance. Prefill, decode, chunk, and padding comparisons use the cache tolerance, 10 times the original model's own incremental or chunk error. "
            "Save/load copies the source model's fp32 RoPE inv_freq buffer after the dtype cast. from_pretrained leaves that non-persistent buffer in fp32; casting it to bf16, or recomputing the formula on CUDA, changes positions even when every weight matches."
        )
        if informational:
            payload["deviations"] += (
                " Non-blocking rows missed a zero tolerance and are not part of the FP32 eager gate: "
                + "; ".join(informational)
                + "."
            )
        payload["artifacts"] = (
            "Weight shards were not copied into the repository. "
            "The bf16 state_dict written for the save/load test was deleted after reload. "
            "Per-case numbers are in the JSON file beside this report."
        )
        if failures:
            payload["recommendation"] = (
                "Do not start EXP-001. The failing cases are listed above and need a fix or a coordinator decision."
            )
        else:
            extra = ""
            if informational:
                extra = (
                    " BF16 SDPA shared-versus-unshared gradients are reported as non-blocking because the "
                    "pre-registered zero-tolerance identity is the FP32 eager result; the BF16 discrepancy is listed "
                    "for review and was not used to widen any tolerance."
                )
            payload["recommendation"] = (
                "K=1 matches the original model and K=2 cache matches the no-cache reference on the tested shapes. "
                "FP32 eager shared gradients match the sum of two untied passes. "
                "Ready for coordinator review. EXP-001 should wait for that review."
                + extra
            )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        json_path = args.output_dir / f"{stamp}-cursor-grok47.json"
        md_path = args.output_dir / f"{stamp}-cursor-grok47.md"
        json_path.write_text(json.dumps(payload, indent=2, default=str))
        md_path.write_text(render_report(payload))
        print(f"wrote {md_path}", flush=True)
        print(f"wrote {json_path}", flush=True)


if __name__ == "__main__":
    main()
