# Experiment reports

当前尚无实验结果。外部 agent 按下面模板提交独立报告到 `experiments/reports/EXP-XXX/<run-id>.md`，通过 PR 回链原 Issue。协调端在此维护审阅后的报告索引；不要多人追加同一文件。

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
