# Shared research board

Board URL: [LoopTF Survey project board](https://github.com/GitHubSummoner/looptf-survey/projects)

## Board columns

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

The external agent reads this board and the linked plan, claims an experiment by changing its status to `Running`, and records progress in [`experiment-reports.md`](experiment-reports.md). The coordinator reads the report, checks whether the evidence meets the acceptance criteria, and creates the next experiment or requests a rerun.

Use GitHub issues or project items for discussion. Keep durable conclusions in this repository.

