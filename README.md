# LoopTF Survey

LoopTF Survey is a living research workspace for tracking Loop Transformer and recurrent-depth language-model research, with a shared experiment loop between this repository and external compute servers.

## Shared board

The shared research dashboard is published on GitHub Pages:

- [中文网页看板](https://githubsummoner.github.io/looptf-survey/)
- [LoopTF Survey 共享研究看板](board/README.md)
- [实验任务与进度（GitHub Issues）](https://github.com/GitHubSummoner/looptf-survey/issues)
- [Agent 必读入口](AGENTS.md)
- [可直接发送给外部服务器 Agent 的 Prompt](agent-prompt.md)
- [Board operating rules](board/README.md)
- [Current experiment plan](board/experiment-plan.md)
- [Experiment reports](board/experiment-reports.md)

If the project board URL changes, update this file and `board/README.md`.

网页看板通过公开 GitHub API 在打开页面或手动刷新时获取最新 Issue 标签与进度入口。
GitHub Issues 是任务状态、领取、进度和审阅的唯一来源；网页不维护独立状态，Markdown 保存协议和报告入口。
API 请求失败时明确显示静态备用链接，不将静态计划当作实时状态；禁用 JavaScript 仍可访问全部导航。
网页源码位于 `docs/`，通过 GitHub Pages 的 `main` 分支 `/docs` 目录发布。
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
