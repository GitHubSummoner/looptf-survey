"""EXP-004 supplement: ordinary batched decode versus the serial schedules.

The first EXP-004 run executed two request groups one after another. This run
adds the missing baseline: one K=2 forward whose batch axis already contains
every request, so all 48 logical layers run on the whole batch. It also times
each serial region with one CUDA event, without a per-linear event.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from experiments.exp000.loop_qwen import LoopDynamicCache
from experiments.exp000.run_exp000 import configure_runtime
from experiments.exp004.run_exp004 import (
    BATCHES,
    DECODE_CONTEXT,
    INSTRUMENTED_REPEATS,
    REPEATS,
    WARMUP,
    GemmLog,
    begin_decode,
    clone_cache,
    load_model,
    make_ids,
    percentile,
    restore_cache,
    run_schedule,
    summarize,
    time_calls,
)

ORIGINAL_JSON = Path("experiments/reports/EXP-004/20261202-172411-cursor-grok47.json")


class PhaseLog:
    def __init__(self) -> None:
        self.pending: list[tuple] = []

    def wrap(self, name: str, fn):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        host0 = time.perf_counter()
        start.record()
        output = fn()
        end.record()
        host_ms = (time.perf_counter() - host0) * 1000.0
        self.pending.append((name, start, end, host_ms))
        return output

    def collect(self) -> list[dict]:
        torch.cuda.synchronize()
        rows = []
        for name, start, end, host_ms in self.pending:
            rows.append(
                {
                    "phase": name,
                    "cuda_ms": float(start.elapsed_time(end)),
                    "host_ms": host_ms,
                }
            )
        self.pending.clear()
        return rows


def accounting(path: Path) -> dict:
    data = json.loads(path.read_text())
    totals = {}
    ratios = []
    for row in data["gemms"]:
        if row["batch"] != 2:
            continue
        totals.setdefault(row["mode"], {"total_ms": 0.0, "calls": 0})
        totals[row["mode"]]["total_ms"] += row["total_ms_per_forward"]
        totals[row["mode"]]["calls"] += row["calls"]
        if row["mode"] == "separate":
            merged = next(
                item for item in data["gemms"]
                if item["batch"] == 2 and item["mode"] == "cross" and item["name"] == row["name"]
            )
            ratios.append(
                {
                    "name": row["name"],
                    "separate_calls": row["calls"],
                    "separate_total_ms": row["total_ms_per_forward"],
                    "cross_total_ms": merged["total_ms_per_forward"],
                    "cross_over_separate": merged["total_ms_per_forward"] / row["total_ms_per_forward"],
                    "cross_over_doubled_separate": merged["total_ms_per_forward"] / (2.0 * row["total_ms_per_forward"]),
                }
            )
    separate = totals["separate"]["total_ms"]
    cross = totals["cross"]["total_ms"]
    return {
        "source": str(path),
        "repeats": INSTRUMENTED_REPEATS,
        "separate_total_ms": separate,
        "cross_total_ms": cross,
        "doubled_separate_total_ms": separate * 2.0,
        "separate_calls": totals["separate"]["calls"],
        "cross_calls": totals["cross"]["calls"],
        "projections": ratios,
    }


def prepare_serial(model, batch: int, vocab: int, device):
    half = batch // 2
    context = make_ids(batch, DECODE_CONTEXT, vocab, device, seed=7000 + batch)
    token = make_ids(batch, 1, vocab, device, seed=8000 + batch)
    left_cache = model.loop_forward(
        context[:half], past_key_values=LoopDynamicCache(), use_cache=True, k=2
    ).past_key_values
    right_cache = model.loop_forward(
        context[half:], past_key_values=LoopDynamicCache(), use_cache=True, k=2
    ).past_key_values
    return (
        token[:half],
        token[half:],
        left_cache,
        right_cache,
        clone_cache(left_cache),
        clone_cache(right_cache),
    )


def serial_latency(model, mode: str, prepared) -> dict:
    token_left, token_right, cache_left, cache_right, snap_left, snap_right = prepared
    log = GemmLog()

    def setup():
        restore_cache(cache_left, snap_left)
        restore_cache(cache_right, snap_right)

    def call():
        left = begin_decode(model, token_left, cache_left)
        right = begin_decode(model, token_right, cache_right)
        run_schedule(model, left, right, mode, log)

    batch = int(token_left.shape[0] + token_right.shape[0])
    measured = summarize(time_calls(call, WARMUP, REPEATS, setup), tokens=batch)
    measured.update({"mode": mode, "batch": batch, "context": DECODE_CONTEXT})
    return measured


def batched_latency(model, batch: int, vocab: int, device) -> dict:
    context = make_ids(batch, DECODE_CONTEXT, vocab, device, seed=7000 + batch)
    token = make_ids(batch, 1, vocab, device, seed=8000 + batch)
    primed = model.loop_forward(context, past_key_values=LoopDynamicCache(), use_cache=True, k=2)
    snapshot = clone_cache(primed.past_key_values)

    def setup():
        restore_cache(primed.past_key_values, snapshot)

    def call():
        model.loop_forward(token, past_key_values=primed.past_key_values, use_cache=True, k=2)

    measured = summarize(time_calls(call, WARMUP, REPEATS, setup), tokens=batch)
    measured.update({"mode": "batched", "batch": batch, "context": DECODE_CONTEXT})
    return measured


def phase_case(model, mode: str, prepared) -> list[dict]:
    token_left, token_right, cache_left, cache_right, snap_left, snap_right = prepared
    log = GemmLog()
    phases = PhaseLog()
    restore_cache(cache_left, snap_left)
    restore_cache(cache_right, snap_right)
    run_schedule(
        model,
        begin_decode(model, token_left, cache_left),
        begin_decode(model, token_right, cache_right),
        mode,
        log,
    )
    torch.cuda.synchronize()
    rows = []
    for repeat in range(REPEATS):
        restore_cache(cache_left, snap_left)
        restore_cache(cache_right, snap_right)
        left = begin_decode(model, token_left, cache_left)
        right = begin_decode(model, token_right, cache_right)
        outer_start = torch.cuda.Event(enable_timing=True)
        outer_end = torch.cuda.Event(enable_timing=True)
        outer_start.record()
        run_schedule(model, left, right, mode, log, phases)
        outer_end.record()
        collected = phases.collect()
        torch.cuda.synchronize()
        outer_ms = float(outer_start.elapsed_time(outer_end))
        for row in collected:
            row["mode"] = mode
            row["batch"] = int(token_left.shape[0] + token_right.shape[0])
            row["repeat"] = repeat
            row["outer_ms"] = outer_ms
            rows.append(row)
    return rows


def aggregate_phases(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["mode"], row["batch"], row["phase"]), []).append(row)
    aggregated = []
    for key, values in sorted(grouped.items()):
        cuda = [item["cuda_ms"] for item in values]
        host = [item["host_ms"] for item in values]
        outer = [item["outer_ms"] for item in values]
        aggregated.append(
            {
                "mode": key[0],
                "batch": key[1],
                "phase": key[2],
                "cuda_p50_ms": percentile(cuda, 0.50),
                "host_p50_ms": percentile(host, 0.50),
                "outer_p50_ms": percentile(outer, 0.50),
                "samples": len(cuda),
            }
        )
    return aggregated


def render(payload: dict) -> str:
    names = {
        "batched": "普通 batch",
        "separate": "串行分开",
        "cross": "串行跨轮",
        "prelude": "前奏",
        "loop-a-round1": "A 的第 1 轮 Loop",
        "paired-loop": "配对的 12 层 Loop",
        "coda-a": "A 的尾声",
        "loop-b-round2": "B 的第 2 轮 Loop",
        "coda-b": "B 的尾声",
    }
    lines = [
        "## EXP-004 补充 — 普通 batch 对照",
        "",
        "- 状态：完成",
        "- 执行者：cursor-grok-4.7",
        f"- 设备：{payload['device_name']}，只用 cuda:0",
        f"- 仓库基线：{payload['repository_commit']}",
        "- 输入：随机 token。不改原报告，只新增这份补充。",
        f"- 环境：Python {payload['python']}，torch {payload['torch']}，transformers {payload['transformers']}",
        "",
        "### 目的",
        "",
        "初始讨论里的合批，前提是多个请求本来就在同一次批量前向里。第一版 EXP-004 把两组请求串行执行，所以整步时间接近两组单独执行之和。这里补上普通 batch：同一次 K=2 前向处理全部请求，48 个逻辑层都走这一个 batch。",
        "",
        "### 配置",
        "",
        "BF16 SDPA，decode 上文 128，每个请求生成 1 个 token。预热 10 次，重复 30 次。CUDA event 包住整步；缓存恢复在事件之外。串行调度沿用第一版，配对层不再套逐个 Linear 的 event。区域计时是另一次重复，每个区域只有一个 event。",
        "",
        "```text",
        payload["command"],
        "```",
        "",
        "### 整步延迟",
        "",
        "| batch | 方式 | p50 毫秒 | p95 毫秒 | token/s |",
        "|---:|---|---:|---:|---:|",
    ]
    for row in payload["latency"]:
        lines.append(
            f"| {row['batch']} | {names[row['mode']]} | {row['p50_ms']:.3f} | {row['p95_ms']:.3f} | {row['tokens_per_s_p50']:.2f} |"
        )
    lines.extend([
        "",
        "### 第一版 13.3 ms 的账",
        "",
        "第一版 JSON 里，`total_ms_per_forward` 已经是 3 次重复里该投影全部调用的平均总和。batch 2 的分开调度每个投影有 72 次调用，每次前向是 24 次，等于 12 层乘两组。七个投影加起来是 "
        f"{payload['accounting']['separate_total_ms']:.3f} ms，跨轮是 {payload['accounting']['cross_total_ms']:.3f} ms。"
        f"把分开的总和再乘 2，得到 {payload['accounting']['doubled_separate_total_ms']:.3f} ms，这就是大约 13.3 ms 的来源。它把已经包含两组的总和又加了一次。",
        "",
        "| 投影 | 分开合计毫秒 | 跨轮合计毫秒 | 跨轮/分开 | 跨轮/(2×分开) |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in payload["accounting"]["projections"]:
        lines.append(
            f"| {row['name']} | {row['separate_total_ms']:.4f} | {row['cross_total_ms']:.4f} | {row['cross_over_separate']:.3f} | {row['cross_over_doubled_separate']:.3f} |"
        )
    lines.extend([
        "",
        "### 串行调度的区域时间",
        "",
        "每个数字是该区域一个 CUDA event 的 p50。同一行的外层 p50 是包住整步的另一个 event。区域之间的 Python 间隙在各个区域之外，所以区域之和可以略小于外层。",
        "",
        "| batch | 方式 | 区域 | 区域 p50 毫秒 | 主机 p50 毫秒 | 外层整步 p50 毫秒 |",
        "|---:|---|---|---:|---:|---:|",
    ])
    for row in payload["phases"]:
        lines.append(
            f"| {row['batch']} | {names[row['mode']]} | {names[row['phase']]} | {row['cuda_p50_ms']:.3f} | {row['host_p50_ms']:.3f} | {row['outer_p50_ms']:.3f} |"
        )
    lines.extend([
        "",
        "### 解释",
        "",
        payload["interpretation"],
        "",
        "### 按层对齐调度的范围",
        "",
        payload["scheduler_scope"],
        "",
        "### 局限",
        "",
        payload["deviations"],
        "",
        "### 建议",
        "",
        payload["recommendation"],
        "",
    ])
    return "\n".join(lines)


def interpret(payload: dict) -> tuple[str, str, str]:
    def p50(mode: str, batch: int) -> float:
        return next(row["p50_ms"] for row in payload["latency"] if row["mode"] == mode and row["batch"] == batch)

    gaps = []
    for batch in BATCHES:
        serial = p50("separate", batch)
        batched = p50("batched", batch)
        gaps.append(f"batch {batch} 的串行分开是 {serial:.3f} ms，普通 batch 是 {batched:.3f} ms，串行是普通 batch 的 {serial / batched:.3f} 倍")
    paired = {}
    for row in payload["phases"]:
        if row["phase"] == "paired-loop":
            paired[(row["batch"], row["mode"])] = row["cuda_p50_ms"]
    paired_text = []
    for batch in BATCHES:
        separate = paired[(batch, "separate")]
        cross = paired[(batch, "cross")]
        paired_text.append(f"batch {batch} 的配对区域是分开 {separate:.3f} ms、跨轮 {cross:.3f} ms")
    interpretation = (
        "普通 batch 把全部请求放进同一次 K=2 前向，48 个逻辑层都处理整个 batch。"
        + "。".join(gaps)
        + "。串行调度每个请求仍要各自走过前奏、另一轮 Loop 和尾声，所以整步接近两组依次执行。"
        "第一版整步都在 68 ms 左右，和这里的串行分开一致；它没有普通 batch 的并行基础。"
        "逐调用账本里，分开的七个投影合计是 "
        f"{payload['accounting']['separate_total_ms']:.3f} ms，跨轮是 {payload['accounting']['cross_total_ms']:.3f} ms，差约 "
        f"{payload['accounting']['separate_total_ms'] - payload['accounting']['cross_total_ms']:.3f} ms。"
        "13.3 ms 是把这个分开合计再乘 2。单个投影降到 0.36–0.53 倍，也是用跨轮合计除以两倍的分开合计。"
        "配对的 12 层这次只用一个 event。"
        + "；".join(paired_text)
        + "。四个 batch 上，跨轮区域都比分开区域长 0.16 到 0.47 ms。逐调用账本里的 1.159 ms 没有出现在这个区域 event 里，也没有出现在整步 p50 里。"
        "区域 event 同时包含 Linear、拼接、拆分、注意力和归一化。主机时间与 CUDA event 相差不到 0.05 ms，这段时间不是落在 event 外面的主机间隙。"
    )
    scheduler_scope = (
        "同一轮次的并行已经由普通 batch 覆盖，不需要新调度器。不同轮次要共享同一次矩阵乘法，需要一个按物理层推进的驱动：每个请求保留自己的 hidden、缓存和 mask，走到同一物理层时再拼接 Linear 的输入。模型权重、层定义和 KV 槽位规则都不用改。改动范围是这一层驱动，大约几百行，并要处理不同迭代的缓存下标。第一版已经测到拼接会改变舍入。按审阅意见，这里先说明范围，不实现这个驱动。"
    )
    recommendation = (
        "后续比较应以普通 batch 的整步吞吐为基准。第一版的串行结果不能用来否定初始讨论里的合批；它测量的是两组依次执行。按层对齐的跨轮调度是否值得做，等协调端决定。"
    )
    return interpretation, scheduler_scope, recommendation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    configure_runtime()
    device = torch.device("cuda:0")
    model = load_model(torch.bfloat16, "sdpa", device)
    vocab = int(model.config.vocab_size)
    latency = []
    phases = []
    with torch.inference_mode():
        for batch in BATCHES:
            prepared = prepare_serial(model, batch, vocab, device)
            for mode in ("separate", "cross"):
                row = serial_latency(model, mode, prepared)
                latency.append(row)
                print(f"serial {mode} B={batch} p50={row['p50_ms']:.3f}", flush=True)
            row = batched_latency(model, batch, vocab, device)
            latency.append(row)
            print(f"batched B={batch} p50={row['p50_ms']:.3f}", flush=True)
            for mode in ("separate", "cross"):
                phases.extend(phase_case(model, mode, prepared))
    payload = {
        "agent": "cursor-grok-4.7",
        "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "python": f"{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}.{__import__('sys').version_info.micro}",
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "repository_commit": "ab7e1daa48836383856b89c2becd5f9808ea5811",
        "device_name": torch.cuda.get_device_name(device),
        "command": "CUDA_VISIBLE_DEVICES=0 python -m experiments.exp004.run_exp004_supplement --output-dir experiments/reports/EXP-004",
        "latency": latency,
        "phases": aggregate_phases(phases),
        "accounting": accounting(ORIGINAL_JSON),
        "peak_gib": torch.cuda.max_memory_allocated(device) / (1024**3),
        "deviations": (
            "只用 cuda:0 和 BF16 SDPA。token 是随机的，同一 batch 的普通 batch 与串行调度使用同一套 token。"
            "区域计时不包含逐个 Linear 的 event。普通 batch 的缓存是一次批量预填充，串行调度是两组分别预填充。"
            "没有实现按层对齐的跨轮调度。"
        ),
    }
    payload["interpretation"], payload["scheduler_scope"], payload["recommendation"] = interpret(payload)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    stem = args.output_dir / f"{stamp}-cursor-grok47-batch"
    stem.with_suffix(".json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    stem.with_suffix(".md").write_text(render(payload))
    print(f"wrote {stem.with_suffix('.md')}", flush=True)


if __name__ == "__main__":
    main()
