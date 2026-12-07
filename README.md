# LLM feature-engineering research source

This repository contains a staged LLM feature-engineering workflow and task-specific experiment adapters. Experts use task/scenario knowledge to propose supplementary measurements, generate an executable extractor and optionally apply a distribution-based correction. Downstream learners evaluate the frozen representation.

This branch, `rework_improve1`, preserves the first improvement exploration. It adds explicit information/cache contracts, ASHRAE supplied-context adapters, independently selectable construction and development-revision modules, SemanticUrban experiments, durable execution and saved-result collectors. It is archived research code; publication does not make the exploratory method an endorsed default or a maintained service.

- [Implementation guide](docs/implementation/improvement_exploration.md): module responsibilities, task flows, information boundaries, entry points, configuration and focused tests.
- [Launcher guide](launchers/README.md): configurable entry points for prompting, ASHRAE, TSC and SemanticUrban.
- [Original staged prompting](tests/auto_prompting): topic/plan/code formation and statistical correction.
- [Task adapters](experiments): ASHRAE and SemanticUrban preparation, qualification and evaluation.

The optional construction module reasons from admitted feature observations. The development-revision module additionally uses aggregate development outcomes. They can be enabled independently; their combined use is outcome-guided even if code-generating roles do not see numerical scores. The guide explains this distinction and the separation from the original correction stage.

Start by inspecting a selected entry point's `--help` or explicit planning mode. Execution requires local data, generated/frozen candidate artifacts, an appropriate environment and a reviewed configuration. Some archived study supervisors contain expired release deadlines and cannot execute a new study unchanged.

Datasets, working logs, experiment results, generated run artifacts, models, API traces, credentials and local configuration are intentionally excluded. This branch publishes implementation and source documentation. It does not include the complete local experiment archive or claim that a fresh clone can reproduce an old run without its separately retained inputs.
