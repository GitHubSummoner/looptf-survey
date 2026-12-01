# Experiment plan

Last reviewed: 2026-12-01

## Decision gate

The first phase tests whether looped inference creates exploitable cross-loop structure before implementing a custom accelerator. We will measure quality and system counters together. A speedup claim is valid only if end-to-end latency or throughput improves under a stated serving workload.

## EXP-001 — Cross-loop representation statistics

**Question:** Are second-loop inputs and updates sparse, low-rank, or otherwise compressible?

**Hypothesis:** Middle-loop hidden-state deltas have lower effective rank and more predictable structure than independently sampled hidden states, especially on reasoning-heavy tokens.

**Protocol:**

- Select one open decoder-only checkpoint and one loop window near 45–60% of depth.
- Run baseline, one-loop, and two-loop inference on fixed prompts covering language, math, code, and long context.
- Save per-layer `x`, candidate output `h`, delta `h-x`, gate values if available, and token metadata.
- Report norms, cosine similarity, singular-value energy curves, channel sparsity, token-wise distributions, and dependence on token difficulty.

**Acceptance criteria:** report raw tensor shapes and sampling details; compare effective ranks at 90%, 95%, and 99% retained energy; include confidence intervals or seed variation.

**Status:** Ready to claim.

## EXP-002 — MoE and attention reuse signals

**Question:** Can routing and sparse-attention choices be reused across loops?

**Protocol:**

- Record expert IDs, router probabilities, attention indices, and top-k overlap across loops.
- Measure overlap by layer, token type, context length, and task.
- Separately test forced reuse against recomputation for quality and latency.

**Acceptance criteria:** report overlap distributions, not only averages; identify cases where reuse changes the answer.

**Dependency:** EXP-001 checkpoint and instrumentation.

**Status:** Planned.

## EXP-003 — Matrix multiplication roofline profile

**Question:** Is loop inference limited by matrix arithmetic, weight movement, or kernel launch overhead?

**Protocol:**

- Profile prefill and decode separately.
- Measure GEMM shapes, achieved TFLOPs, HBM traffic, L2 hit rate, Tensor Core utilization, and kernel occupancy.
- Compare one request, static batch, and continuous batch.

**Acceptance criteria:** provide end-to-end latency/throughput and per-kernel counters on named hardware; include the unmodified baseline.

**Dependency:** EXP-001.

**Status:** Planned.

## EXP-004 — Cross-loop GEMM batching

**Question:** Can tokens from different requests and loop iterations be grouped by shared weights to improve utilization?

**Protocol:**

- Build a scheduler prototype that groups compatible tokens by layer/loop stage.
- Compare against ordinary continuous batching under identical service-level limits.
- Measure throughput, p50/p95 latency, queueing delay, and quality.

**Acceptance criteria:** show whether gains survive end-to-end scheduling overhead.

**Dependency:** EXP-003.

**Status:** Planned.

## EXP-005 — Delta and low-rank second-loop computation

**Question:** Can the second-loop GEMM use a compressed update?

**Protocol:**

- Compare full recomputation with dense delta, channel-sparse delta, and rank-k delta approximations.
- Sweep rank and error tolerance.
- Include the cost of producing, storing, and applying the approximation.

**Acceptance criteria:** report quality loss and wall-clock speedup; reject FLOP-only wins that do not improve end-to-end latency.

**Dependency:** EXP-001 and EXP-003.

**Status:** Planned.

## EXP-006 — Safe early exit or partial second loop

**Question:** Can a cheap predictor skip or shorten the second loop?

**Protocol:**

- Evaluate gate magnitude, first-loop confidence, delta predictors, and router stability as exit signals.
- Compare token-level and sequence-level policies.
- Measure quality at fixed compute budgets.

**Acceptance criteria:** report the quality–compute Pareto curve and failure cases.

**Dependency:** EXP-001.

**Status:** Planned.

