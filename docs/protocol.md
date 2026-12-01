---
title: Qwen3-4B 循环深度实验协议
lang: zh-CN
---

[返回实验看板](./)

# Qwen3-4B 循环深度实验协议

服务器从 [EXP-000](https://github.com/GitHubSummoner/looptf-survey/issues/1) 起步。已有资源为 4 × A800 80G，无硬性时限。以下是执行协议，实测值与放行决定由审阅者写回 Issue。每张表的“可选”列只用于独立消融，须注明偏离项。

## G0 环境与基线
{: #g0}

| 项目 | 推荐执行 | 可选 | 验收证据 | 出处与支持范围 |
|---|---|---|---|---|
| 模型与环境 | 使用原始 `Qwen/Qwen3-4B`，模型、tokenizer、chat template 同锁 `1cfa9a7208912126459214e8b04321603b3df60c`。先单卡。记录仓库 SHA、权重清单、GPU/驱动、CUDA、torch、transformers 版本与 backend | 导出环境锁与显存快照 | 配置核对 36 层、hidden 2560、32 Q heads、8 KV heads、head_dim 128、绑定词嵌入；保存可重跑命令 | [固定配置](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/config.json)、[模型卡](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/README.md)、[技术报告](https://arxiv.org/abs/2505.09388)分别支持实例配置、用法、模型家族背景 |
| 数值标尺 | 原模型与 wrapper 使用相同输入、mask、权重和 eval 模式。先 FP32 eager，关闭 matmul/cuDNN TF32，再切 BF16 SDPA；每种 backend 独立测原模型重复运行及切换误差 | 加测逐层 hidden 以定位首个偏差 | 在开发输入上预先登记绝对/相对容差与近零分母处理，记录 max/mean 误差、top-1 分歧和失败样本。K=1 超标即暂停 | [PyTorch 数值说明](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)解释精度差异，不提供本模型通用容差 |

## G1 前向与缓存

| 项目 | 推荐执行 | 可选 | 验收证据 | 出处与支持范围 |
|---|---|---|---|---|
| 块级共享 | 按零基半开区间执行 `[0,12) → [12,24) × K → [24,36)`。K 是整个中块的总执行次数。每次先走完 12 层，沿用原层内残差与归一化，无输入重注入或额外 norm | K=3 做深度敏感性 | 打印 K=1/2/3 的物理层调用序列与 36/48/60 次逻辑调用；物理层始终 36 个，按对象/存储去重计参数，检查 embedding 与 LM head 同权 | [Universal Transformer](https://arxiv.org/abs/1807.03819)支持共享变换的动机；窗口与 K 是本站设计 |
| V1/V2 | V1 朴素执行。V2 仅改第二次中块：令 x 为该轮入口，B 为完整中块，输出 `x + α(B(x) − x)`。固定标量 α，第一轮保持原样 | 开发集预注册中间 α，与两个端点同报 | K=2 时 α=0 对照 K=1，α=1 对照 V1 K=2，逐 token 校验；记录范数、非有限值与失败输入 | [零训练循环](https://arxiv.org/abs/2605.23872)支持对照动机，[GLM 官方](https://z.ai/blog/glm-5.4)讨论其门控与复用。固定 α 不是对其训练方法的复现；200K 长文本 SFT 描述不能换算成优化步数 |
| KV、位置与隔离 | K=2 使用 48 个逻辑层独立 K/V，以执行序号寻址。重复访问同一物理层时保留原 token 的 position id 和 RoPE，相同因果边界，只沿 token 轴累积序列 | 按长度、批次与 chunk 大小交叉测试 | 强制同一串 token，逐位置比对全前缀无 cache 与 prefill+逐步 decode 的 logits；覆盖左右 padding 的有效位、分块 prefill、混长批、交错请求与清空后新请求，对照逐请求独跑。记录每槽长度及 mask，检查未来 token 扰动不改变此前 logits | [HF cache](https://huggingface.co/docs/transformers/en/cache_explanation)支持缓存与 mask 约定，[RoPE](https://arxiv.org/abs/2104.09864)支持位置机制；48 槽是本展开图的要求 |

## G2 梯度与恢复

| 项目 | 推荐执行 | 可选 | 验收证据 | 出处与支持范围 |
|---|---|---|---|---|
| 反传 | 单卡短序列 K=2 全展开，不 detach。用两个初值相同但互不绑定的中块副本作参考，保持 loss、mask 和归约相同 | 检查输入梯度和一步更新 | 对每个共享可训练张量验证 `g_shared ≈ g_pass1 + g_pass2`，列出误差、缺失梯度和参数计数 | [Autograd](https://docs.pytorch.org/docs/stable/notes/autograd.html)支持链式法则和梯度累积，[继续训练 retrofit](https://arxiv.org/abs/2511.07384)仅作训练路线依据 |
| 显存与恢复 | 单卡通过后加 activation checkpointing，再扩至多卡。保存物理权重、适配器、K/α、optimizer、scheduler、步数、采样游标及 RNG。重建绑定后恢复 | 对照启停 checkpointing 的显存、耗时与梯度 | 在相同样本与随机状态下比较恢复前后 logits、下一步 loss/参数更新；检查共享引用、绑定 embedding、去重权重和各 rank 梯度 | [Checkpoint](https://docs.pytorch.org/docs/stable/checkpoint.html)支持重算机制，[Serialization](https://docs.pytorch.org/docs/stable/notes/serialization.html)说明存储与 state_dict |
| 训练对照 | 冻结底座，同一物理 linear 的 LoRA 跨轮共享。比较未训练原模、零训练 loop、训练 loop、同训练 token 且同可训练参数的非 Loop LoRA。数据、rank、token 预算均待确定，先在 Issue 锁定再启动训练阶段 | 提案中比较 target modules 分配；同时记录实际 FLOPs | 附参数逐项账本、有效非 padding token 总数、数据版本/去重/划分、步数与优化器设置；相同数据顺序与评测协议。预算未齐只交设计 | [LoRA](https://arxiv.org/abs/2106.09685)支持低秩更新，[Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672)研究逐层 LoRA，不能代替 shared LoRA 的实测 |

## G3 质量与表示

| 项目 | 推荐执行 | 可选 | 验收证据 | 出处与支持范围 |
|---|---|---|---|---|
| 开发与正式评测 | 先用独立开发题校验模板、解析器与截断。五项正式评测延后：AIME25、GPQA-Diamond、MMLU-Pro、IFBench、AA-LCR。冻结协议后才读取正式结果，不用正式题选 α、rank 或阈值 | 先用合成小题验证计分与长上下文路径 | 为每项登记数据/划分 revision、评测器 commit、提示模板、抽样数与 seed、评分器版本、题数与失败分母；数学题记答案抽取，选择题记选项顺序，指令题记约束通过率，长文本题记裁剪与判分方式 | [Qwen3 技术报告](https://arxiv.org/abs/2505.09388)支持模型评测背景；这五项组合和放行次序由项目定义 |
| Thinking 与统计 | 显式 `enable_thinking=True`，按卡推荐采样 T=0.6、top_p=0.95、top_k=20、min_p=0；所有条件共享生成上限、停止规则与题目。保存逐题逐次结果 | 单列非 thinking 消融；按任务报告 pass@1 或有足够样本的 pass@k | 报原始分数、配对差与按题重采样的置信区间；分开记输入、thinking、最终答案及总生成长度、截断率、无效答案、延迟和显存。固定 token 的正确性检查独立于自由生成 | [固定模型卡](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/README.md)支持采样建议，统计口径属本协议 |
| 真实 linear 输入 | 用相同请求、token 位置、物理层和投影名配对两轮 linear 的真实输入，注明张量形状、dtype、采样掩码与样本量。统计差分范数、余弦、通道稀疏率和 SVD 90/95/99% 能量秩 | 按 prefill/decode、长度与 token 类型分层，加入打乱配对对照 | 附可复算的脱敏样本或摘要与采集命令；独立无 hook 运行用于计时 | [零训练循环研究](https://arxiv.org/abs/2605.23872)支持跨轮研究背景，低秩及其收益须由本实验检验 |

## G4 系统收益

[Roofline 作者技术报告（开放全文入口）](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html)

| 项目 | 推荐执行 | 可选 | 验收证据 | 出处与支持范围 |
|---|---|---|---|---|
| 性能基线 | 同机同 backend、批量与长度分布，对照原模和精确 V1。预热、CUDA 同步、多次重复，分别报告 prefill/decode、TTFT、每输出 token 时延、吞吐、峰值显存、p50/p95 | 另跑 profiler 采集 GEMM 形状、FLOPs、HBM 流量与带宽、L2 命中率、利用率 | 给出负载、工具版本、重复数与离散程度；计算强度对照 A800 实测带宽/算力。带采集开销的运行只用于归因 | [Roofline](https://doi.org/10.1145/1498765.1498785)支持瓶颈分析，[FlashAttention](https://arxiv.org/abs/2205.14135)支持 IO 成本分析，两者均不保证 loop 加速 |
| 精确调度与近似 | 跨请求合批先过 G1 的隔离/等价测试。低秩、delta、跳层和早退另报近似误差、质量与覆盖率 | 扫描 rank/阈值，在同一服务约束画质量–延迟曲线 | 端到端计入排队、压缩、搬运与恢复，对照精确 loop 和原模型，注明加速比分母；只有同负载墙钟改善才报告系统加速 | [FlashAttention](https://arxiv.org/abs/2205.14135)提供精确 IO 优化示例；近似方法的质量与速度需分别测量 |

## 任务与放行
{: #handoff}

| 卡片 | 交付与依赖 |
|---|---|
| [EXP-000](https://github.com/GitHubSummoner/looptf-survey/issues/1) | 顺序提交 G0 环境、G1 正确性与 G2 最小反传/恢复证据。协调端逐门记录通过、重跑或阻塞。训练预算另议 |
| [EXP-001](https://github.com/GitHubSummoner/looptf-survey/issues/2) | EXP-000 审阅后执行 G3 配对采集与开发评测；正式五项须待协议冻结和放行 |
| [EXP-003](https://github.com/GitHubSummoner/looptf-survey/issues/4) | EXP-001 提供形状和负载后执行 G4 基线分析 |
| [EXP-004](https://github.com/GitHubSummoner/looptf-survey/issues/5) / [EXP-005](https://github.com/GitHubSummoner/looptf-survey/issues/6) / [EXP-006](https://github.com/GitHubSummoner/looptf-survey/issues/7) | G3 与 EXP-003 审阅后，分别验证精确合批、低秩近似、提前退出 |
| [EXP-002](https://github.com/GitHubSummoner/looptf-survey/issues/3) | MoE 推迟。当前 checkpoint 是 dense；待独立 MoE 模型、预算及协议确定后再领取 |
| [PAPER-001](https://github.com/GitHubSummoner/looptf-survey/issues/8) | 可独立核查原文，按模型/训练设置标明支持范围，反馈至原 Issue |
