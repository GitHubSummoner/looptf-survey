# Survey index

## Core references

以下为初始候选书目，来自前期检索；尚未完成逐篇、逐版本复核。以 [PAPER-001](https://github.com/GitHubSummoner/looptf-survey/issues/8) 的证据笔记为准，不将对话中的数字直接作为结论。

- [Universal Transformers](https://arxiv.org/abs/1807.03819) — recurrent depth, weight sharing, and adaptive computation time.
- [Reasoning with Latent Thoughts: On the Power of Looped Transformers](https://arxiv.org/abs/2502.17416) — effective depth and latent reasoning.
- [Scaling up Test-Time Compute with Latent Reasoning](https://arxiv.org/abs/2502.05171) — recurrent-depth models and test-time compute.
- [Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence](https://arxiv.org/abs/2511.07384) — continued-training conversion of pretrained models.
- [Training-Free Looped Transformers](https://arxiv.org/abs/2605.23872) — frozen-checkpoint inference-time looping.
- [Retrofitting Recurrent Depth into a Pretrained Language Model](https://arxiv.org/abs/2608.11233) — adapters, bridges, and recurrent-depth installation.
- [GLM-5.4 official report](https://z.ai/blog/glm-5.4) — large-scale gated looping, KV reuse, and sparse-index reuse.
- [GLM-5 technical report](https://arxiv.org/abs/2602.15763) — base MoE, DSA, and long-context infrastructure.

## Working synthesis

Looping adds effective depth by repeatedly applying a shared transformation. The main expected benefit is iterative reasoning and latent refinement. The main risks are representation drift, activation growth, overthinking, and sequential latency. System research should distinguish parameter reuse, weight-traffic reuse, and actual arithmetic reduction.
