# LoopTF Survey

LoopTF Survey is a living research workspace for tracking Loop Transformer and recurrent-depth language-model research, with a shared experiment loop between this repository and external compute servers.

## Shared board

The project board is maintained on GitHub:

- [LoopTF Survey 共享研究看板](board/README.md)
- [实验任务与进度（GitHub Issues）](https://github.com/GitHubSummoner/looptf-survey/issues)
- [Agent 必读入口](AGENTS.md)
- [Board operating rules](board/README.md)
- [Current experiment plan](board/experiment-plan.md)
- [Experiment reports](board/experiment-reports.md)

If the project board URL changes, update this file and `board/README.md`.

当前看板采用版本化 Markdown + GitHub Issues，支持跨服务器领取、反馈与审阅。
原生 GitHub Projects 尚未创建：当前 GitHub 授权缺少 `project` scope。

## Research questions

1. Can a pretrained model gain useful reasoning depth by reusing a middle stack of layers?
2. When does frozen, training-free looping help or hurt?
3. Can cross-loop similarity reduce matrix-multiplication cost?
4. Which signals support safe skipping, low-rank delta computation, shared KV, or cross-request batching?
5. How do quality, latency, memory traffic, and throughput trade off?

## Repository map

- `survey/`: papers, models, and technical notes.
- `board/`: shared planning, status, and feedback protocol.
- `experiments/`: experiment specifications and reproducibility notes.
- `CONTRIBUTING.md`: instructions for human contributors and agents.

## Current scope

The initial focus is looped decoder-only Transformers, especially:

- retrofitting recurrence into pretrained models;
- gated or damped recurrent updates;
- recurrent-depth reasoning and latent computation;
- KV/index reuse;
- matrix multiplication and inference-system acceleration.

Claims should be tagged as `official`, `paper`, `measurement`, `hypothesis`, or `unverified`.
