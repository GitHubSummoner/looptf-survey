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

## 任务依赖

| Issue | 内容 | 初始依赖 |
|---|---|---|
| [#1 EXP-000](https://github.com/GitHubSummoner/looptf-survey/issues/1) | 基线、环境和 smoke test | 可领取 |
| [#2 EXP-001](https://github.com/GitHubSummoner/looptf-survey/issues/2) | 跨轮差分统计 | EXP-000 |
| [#3 EXP-002](https://github.com/GitHubSummoner/looptf-survey/issues/3) | MoE/注意力复用（延后） | 独立模型、预算及协议 |
| [#4 EXP-003](https://github.com/GitHubSummoner/looptf-survey/issues/4) | GEMM 性能分析 | EXP-001 |
| [#5 EXP-004](https://github.com/GitHubSummoner/looptf-survey/issues/5) | 跨轮合批 | EXP-003 |
| [#6 EXP-005](https://github.com/GitHubSummoner/looptf-survey/issues/6) | 低秩/增量计算 | EXP-001/003 |
| [#7 EXP-006](https://github.com/GitHubSummoner/looptf-survey/issues/7) | 提前退出 | EXP-001/003 |
| [#8 PAPER-001](https://github.com/GitHubSummoner/looptf-survey/issues/8) | 初始文献逐项核查 | 可领取 |
| [#19 EXP-007](https://github.com/GitHubSummoner/looptf-survey/issues/19) | K=2 + LoRA 与 K=1 + LoRA 的能力对照（[说明](exp007-training-protocol.md)） | EXP-000 |
| [#22 EXP-008](https://github.com/GitHubSummoner/looptf-survey/issues/22) | 零训练窗口扫描与已发表结果的独立复核，只做推理。第一层完成；第二层（全量确认）进行中 | EXP-000 |
| [#23 EXP-009](https://github.com/GitHubSummoner/looptf-survey/issues/23) | 训练后两轮差异复测，只做推理。搁置 | EXP-007 的检查点 |
| [#24 EXP-010](https://github.com/GitHubSummoner/looptf-survey/issues/24) | 带门控的循环改造训练（[说明](exp010-training-protocol.md)）。第一个种子完成，M1 不成立；第二个种子取消 | EXP-000 |
| [#25 EXP-012](https://github.com/GitHubSummoner/looptf-survey/issues/25) | 重复数据下的正则效应（[说明](exp012-training-protocol.md)） | 已放行 |
| [#26 EXP-011](https://github.com/GitHubSummoner/looptf-survey/issues/26) | 选择性共享：共享 MLP、每遍一份注意力 | 已放行，先训练；EXP-010 的检查点 |

上表是初始依赖，当前状态以各 Issue 的标签为准。投稿目标、时间表和当前任务队列见 [投稿计划](submission-plan.md)；总体方向、候选 idea 和里程碑见 [方向评估与规划](research-direction.md)；初始任务的逐条对照见 [结论台账](initial-task-tracking.md)。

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
