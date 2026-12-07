# LLM feature-engineering experiments

Research source for a staged LLM workflow that proposes supplementary semantic features, compiles an extractor and applies one observation-statistics correction before downstream evaluation. The repository contains shared prompting components, ASHRAE forecasting, SUMO traffic signal control and SemanticUrban point-cloud classification.

The project is closed. This branch preserves implementation and tests for reference; opening the repository does not authorize or automatically start new experiments.

- [Feedforward study implementation](docs/implementation/feedforward_study.md): architecture, variants, information contracts, command-line interfaces, validation and resumption.
- [Experiment launchers](launchers/README.md): earlier Windows launch configurations and local interpreter/data setup.
- [Source-only study harness](archive/laststand_harness/README.md): archived coordinators and fixtures with explicit restoration prerequisites.

Experiment data, generated feature programs, runtime manifests, measured results, model weights, working notes, request/response traces and credentials are not part of this source publication. Configure local inputs and use the relevant task environment before running an entry point. Plan/help modes and saved-only collectors are distinguished from API/training commands in the implementation guide.
