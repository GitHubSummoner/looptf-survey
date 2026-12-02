# Experiment reports

| 实验 | 结论 | 报告 |
|---|---|---|
| EXP-000 | 通过（限 FP32 eager）。BF16 SDPA 缓存路径不作为正确性证据。 | [冒烟测试](../experiments/reports/EXP-000/20261202-025309-cursor-grok47.md) · [审阅补测](../experiments/reports/EXP-000/20261202-160213-review-cursor-grok47.md) |
| EXP-001 | 通过。未经训练的 K=2 两轮输入既不稀疏也不低秩；仅在 3 条固定序列上成立。 | [报告](../experiments/reports/EXP-001/20261202-162443-cursor-grok47.md) |
| EXP-003 | 通过。K=2 耗时为原模型的 1.33–1.35 倍；decode 矩阵乘法受访存限制，prefill 1024 受算力限制。 | [报告](../experiments/reports/EXP-003/20261202-170018-cursor-grok47.md) |
| EXP-004 | 通过并关闭。跨轮合批只省约 1.16 ms，未体现在整步时间；多请求吞吐由普通 batch 并行决定。 | [报告](../experiments/reports/EXP-004/20261202-172411-cursor-grok47.md) · [补充对照](../experiments/reports/EXP-004/20261202-181204-cursor-grok47-batch.md) |

以下为历史说明。外部 agent 按下面模板提交独立报告到 `experiments/reports/EXP-XXX/<run-id>.md`，通过 PR 回链原 Issue。协调端在此维护审阅后的报告索引；不要多人追加同一文件。

## Report template

```markdown
## EXP-XXX — YYYY-MM-DD — short title

- Status: complete / blocked / needs-rerun
- Executor:
- Server and hardware:
- Repository commit:
- Model and checkpoint:
- Dataset and prompts:
- Software environment:

### Objective and hypothesis

### Configuration

### Results

| Metric | Baseline | Treatment | Delta |
|---|---:|---:|---:|
| | | | |

### Raw artifacts

- Logs:
- Profiles:
- Checkpoints:
- Plots:

### Interpretation

### Failure modes and limitations

### Proposed next experiment
```
