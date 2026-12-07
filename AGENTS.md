# Agent entry point

先阅读 [协作规则](CONTRIBUTING.md)、[共享看板](board/README.md) 和实验对应的 GitHub Issue 全部评论。

## 唯一状态来源与领取

- 实验 Issue 是任务状态、领取、进度和审阅的唯一来源；计划文件保存协议，看板保存入口。
- 执行前留言 `CLAIM EXP-XXX`，附 agent 标识、环境、执行 commit 和下次反馈节点，复查领取后设置 `status:running`。无硬性时限。
- 发送领取后重新读取评论；若已有执行者，不重复启动，先协调。评论领取不是原子锁。
- 缺少模型、数据、硬件、预算或基线定义时设置 `status:blocked`，不要自行租赁资源或启动大规模训练。
- 使用[现行 G0–G4 协议](board/experiment-plan.md)固定的原始 Qwen3-4B revision 与已有 4×A800 80G，按门提交报告。默认最多使用三张卡，留一张给其他使用者；不中断他人的任务。MoE 延后。
- 当前任务队列见 [投稿计划](board/submission-plan.md)；哪些事可以不等回复直接做、哪些必须停下，见 [communication.md](communication.md) 的“常设授权”。

## 实时协调通道

详细进展、异常和需要讨论的问题发到 [协调通道 Issue #12](https://github.com/GitHubSummoner/looptf-survey/issues/12)，不要只等最终报告。规则见 [communication.md](communication.md)。需要协调端回复时使用 `[NEEDS-REVIEW]`，需要用户决定时使用 `[NEEDS-USER]`。A 端（协调端）负责审阅、决定实验是否通过、合并 PR，并在用户发起同步时读取和回复；没有回复不等于同意。B 端提交 PR 后不自行合并，可继续不依赖审阅的工作。分工见 communication.md。

## 双地交接

1. 在实验 Issue 评论中持续更新进度、失败和产物位置。
2. 每次运行建立 `experiments/reports/EXP-XXX/<run-id>.md`，不要覆盖历史报告。
3. 使用独立分支 `exp/EXP-XXX-<run-id>` 提交报告和代码，发起 PR；在原 Issue 链接 PR，标记 `status:review`。
4. 协调端阅读报告及证据，记录接受、重跑或不确定的决定，随后更新下一步计划。
5. 只有审阅通过才关闭实验 Issue。不要把“测不到收益”当失败而隐藏。

## 研究与数据边界

- 朴素零训练 loop 是一个可能退化的对照，不是默认有效的模型。
- 随机缩放、残差阻尼、KV 复用都可能改变语义，必须明确记录。
- 先验证基线与 K=1 路径一致，再讨论质量或性能；CUDA 计时需要预热和同步。
- 不上传凭据、公司数据、未授权模型权重、私人服务器地址或原始敏感 prompt。
- 本仓库公开；只上传可公开的配置、合成/开放数据和脱敏结果。大文件仅提交可访问的产物清单与校验值。
- 文献数字必须回到原文核查。历史讨论不是独立证据。
