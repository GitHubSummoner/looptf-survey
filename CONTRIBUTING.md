# Collaboration rules

This repository is a shared research handoff point. Agents working on external servers should read this file and [`board/README.md`](board/README.md) before changing anything.

## Workflow

1. Read the current board, experiment plan, and latest experiment reports.
2. Pick a card or experiment with an explicit status.
3. Do not silently change the research question or evaluation protocol.
4. Record commands, commit/version identifiers, hardware, software environment, and failures.
5. Write a report before marking an experiment complete.
6. If results change the next decision, add a concrete next-step proposal.

## Evidence rules

- Separate facts from hypotheses.
- Link the original paper, model card, code, or measurement.
- Never report an unverified number as an established result.
- Keep negative results and failed runs.
- Preserve raw logs and metadata when practical.

## External-server handoff

External agents work on their own server and submit individual reports through a PR under `experiments/reports/EXP-XXX/`, linked from the existing experiment Issue. Follow `AGENTS.md`; do not overwrite the shared report index. Reports must include:

- experiment ID;
- objective and hypothesis;
- exact model/checkpoint;
- code revision and configuration;
- hardware and software;
- dataset and evaluation protocol;
- results and uncertainty;
- interpretation;
- proposed next experiment.

The A-side coordinator reviews reports, merges accepted pull requests, updates `board/experiment-plan.md`, and records the decision on the board and in the coordination channel (issue #12). The B-side executor submits reports and pull requests but does not merge its own pull requests.
