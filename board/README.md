# Shared research board

入口：[实验 Issues](https://github.com/GitHubSummoner/looptf-survey/issues) · [Agent 必读规则](../AGENTS.md) · [实验协议](experiment-plan.md) · [报告格式](experiment-reports.md)

[中文网页看板](https://githubsummoner.github.io/looptf-survey/) 提供研究导航、实验协议、最新 Issue 标签与报告入口。
Issues 是状态、领取、进度和审阅的唯一来源；网页读取公开 API，失败时明确回退到静态入口。本文件保留协议与导航。

| 板块 | 入口 |
|---|---|
| 待领取实验 | [Ready](https://github.com/GitHubSummoner/looptf-survey/issues?q=is%3Aopen+label%3Astatus%3Aready) |
| 计划与依赖 | [Planned](https://github.com/GitHubSummoner/looptf-survey/issues?q=is%3Aopen+label%3Astatus%3Aplanned) |
| 执行进度 | [Running](https://github.com/GitHubSummoner/looptf-survey/issues?q=is%3Aopen+label%3Astatus%3Arunning) |
| 实验报告待审 | [Review](https://github.com/GitHubSummoner/looptf-survey/issues?q=is%3Aopen+label%3Astatus%3Areview) |
| 阻塞与协调 | [Blocked](https://github.com/GitHubSummoner/looptf-survey/issues?q=is%3Aopen+label%3Astatus%3Ablocked) |
| 研究进展 | [Survey](https://github.com/GitHubSummoner/looptf-survey/issues?q=is%3Aopen+label%3Asurvey) |

每张实验卡片同时承载计划、执行评论、报告链接和下一步决定。任何时候只保留一个 `status:*` 标签。

## Board columns

## 初始任务

| Issue | 内容 | 初始依赖 |
|---|---|---|
| [#1 EXP-000](https://github.com/GitHubSummoner/looptf-survey/issues/1) | 基线、环境和 smoke test | 可领取 |
| [#2 EXP-001](https://github.com/GitHubSummoner/looptf-survey/issues/2) | 跨轮差分统计 | EXP-000 |
| [#3 EXP-002](https://github.com/GitHubSummoner/looptf-survey/issues/3) | MoE/注意力复用 | EXP-001 |
| [#4 EXP-003](https://github.com/GitHubSummoner/looptf-survey/issues/4) | GEMM 性能分析 | EXP-001 |
| [#5 EXP-004](https://github.com/GitHubSummoner/looptf-survey/issues/5) | 跨轮合批 | EXP-003 |
| [#6 EXP-005](https://github.com/GitHubSummoner/looptf-survey/issues/6) | 低秩/增量计算 | EXP-001/003 |
| [#7 EXP-006](https://github.com/GitHubSummoner/looptf-survey/issues/7) | 提前退出 | EXP-001 |
| [#8 PAPER-001](https://github.com/GitHubSummoner/looptf-survey/issues/8) | 初始文献逐项核查 | 可领取 |

- `Inbox`: newly found papers, ideas, or measurements.
- `Reading`: actively extracting a paper or implementation detail.
- `Experiment plan`: executable experiment specifications awaiting or ready for external execution.
- `Running`: an external agent has claimed the experiment.
- `Experiment report`: results awaiting review.
- `Next step`: decisions produced after reviewing evidence.
- `Completed`: closed items with a linked result.

## Card format

Every card should contain:

- a stable ID, such as `EXP-001` or `PAPER-001`;
- one sentence describing the question;
- links to source material;
- owner and environment, if applicable;
- acceptance criteria;
- dependencies;
- current status.

## Handoff protocol

The external agent reads this board and the linked plan, claims an experiment in its Issue, and records progress in Issue comments. Submit an individual report through a PR under `experiments/reports/EXP-XXX/`. The coordinator reviews evidence and links accepted reports in [`experiment-reports.md`](experiment-reports.md), then creates the next experiment or requests a rerun.

Use GitHub issues or project items for discussion. Keep durable conclusions in this repository.
