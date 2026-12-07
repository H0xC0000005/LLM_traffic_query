# Retired collective plan review

This directory preserves the removed collective-review implementation for source inspection. It is outside the active import and launcher paths. The current `rework_improve1` workflow does not enable it, and the later explicit-alternative construction and development-revision modules are different mechanisms.

The snapshot is source-only: implementation, templates, configuration, tests and the historical launcher documentation. It does not contain run logs, generated extractors, model outputs, prompts sent during experiments, metrics or working discussions.

## The preserved mechanism

After experts form concrete plans, a coordinator reviews the full plan collection against task/scenario knowledge, baseline meanings and the declared information contract. It records each expert's information sources, task mechanism, expected complementarity and a keep/revise decision. A flagged expert gets at most one revision. A final review records unresolved advice and qualifies semantic topic separation; it does not start another revision cycle.

- `b-fixed` permits changes to concrete realization while preserving topic identity and summary.
- `b-full` permits a flagged expert to refine or replace its topic together with its plan, retaining the same expert identifiers and bounded atomic topics.
- Review uses an explicit static context allowlist. It does not receive learner results or feature-distribution observations and does not add another statistical-correction pass.
- Structural/schema checks validate protocol consistency. They do not establish feature usefulness or prove semantic claims.

## Source layout

`source/` preserves original repository-relative paths:

| Snapshot files | Responsibility |
| --- | --- |
| [`plan_review.py`](source/tests/auto_prompting/aprompt/plan_review.py) | Bounded collection review, per-expert revision, topic policy and final qualification. |
| [`topic_to_code_orchestrator.py`](source/tests/auto_prompting/aprompt/topic_to_code_orchestrator.py) | Integrates the review between concrete planning and subsequent code generation. |
| [`phase3_orchestrator.py`](source/tests/auto_prompting/aprompt/phase3_orchestrator.py) | Preserves the pre-removal correction interface and canonical plan propagation. |
| [`run_phase_1_2.py`](source/tests/auto_prompting/run_phase_1_2.py), [`run_phase_3.py`](source/tests/auto_prompting/run_phase_3.py) | Historical CLI integration and artifact routing. |
| [`refinement_dry_run.py`](source/tests/auto_prompting/aprompt/refinement_dry_run.py) | Bounded fake-client workflow support. |
| [`template_phase2_improve1.yaml`](source/tests/auto_prompting/templates/template_phase2_improve1.yaml) | Review and revision prompt templates. |
| [`ashrae_improve1_workflow.yaml`](source/launchers/configs/ashrae_improve1_workflow.yaml) | Historical launcher recipe containing the removed choices. |
| [`test_improve1.py`](source/tests/auto_prompting/test_improve1.py), [`test_generation_profile.py`](source/tests/auto_prompting/test_generation_profile.py) | Original bounded contract/integration fixtures. |
| [`generation_profile.py`](source/experiments/ashrae/generation_profile.py), [`recording.py`](source/tests/auto_prompting/aprompt/recording.py) | Supporting task-profile and recording snapshots. |
| [`Historical launcher README`](source/launchers/README.md) | Original integration documentation. Its relative links and local examples describe the historical repository layout, not this narrow archive. |

## Inspection and restoration

The source files retain their original bytes. Eleven files correspond to paths changed or removed when collective review was retired; two supporting dependency snapshots preserve the associated profile and recording definitions. Other ordinary prompting/runtime dependencies remain elsewhere in the repository and are not duplicated here.

This is a selective history snapshot, not a self-contained installable package. Importing archived files as if they were a parallel live package can mix incompatible shared modules. To inspect executable behavior, create a separate versioned checkout, compare current shared interfaces, restore the required original-relative files together, and qualify the integrated path. Do not overwrite active orchestrators or copy an entire old working directory over later work. Old launch recipes can depend on private generated inputs, interpreter configuration and expired execution windows, which are not supplied here.

For the active code on this branch, use the [improvement implementation guide](../../docs/implementation/improvement_exploration.md) and current [launcher guide](../../launchers/README.md). Publishing this snapshot does not schedule or authorize a new experiment.
