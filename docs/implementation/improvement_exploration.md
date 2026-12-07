# Improvement exploration implementation

This branch preserves the first feature-workflow improvement implementation. It extends the original staged workflow with explicit input contracts, supplied-context handling, independently enabled semantic-construction and development-revision modules, and task adapters for ASHRAE and SemanticUrban. It is an archived research implementation, not an endorsed default method or a claim that any refinement improves performance. Experimental outcomes, working discussions and run artifacts are outside this source guide.

The original prompting stages remain available. The optional modules have separate entry points so that selecting an experiment does not silently opt into a different feedback mechanism.

## Architecture and responsibilities

| Layer | Responsibility and source |
| --- | --- |
| Original formation | Topic formation, overlap resolution, scenario-specific planning, expert code generation and assembly remain under [`tests/auto_prompting/aprompt/`](../../tests/auto_prompting/aprompt). The CLI entry points are [`run_phase_1_2.py`](../../tests/auto_prompting/run_phase_1_2.py) and [`run_phase_3.py`](../../tests/auto_prompting/run_phase_3.py). Phase 3 is the existing distribution-based correction stage. |
| Common information contracts | [`contracts.py`](../../tests/auto_prompting/aprompt/contracts.py) checks declared input, target, state and output requirements. [`generation_profile.py`](../../experiments/ashrae/generation_profile.py) builds the ASHRAE task profile with complete baseline meanings. [`topic_replay.py`](../../tests/auto_prompting/aprompt/topic_replay.py) saves/restores a checked topic prefix for comparisons that deliberately hold topics fixed. |
| Immutable study state | [`semantic_study_state.py`](../../tests/auto_prompting/aprompt/semantic_study_state.py) defines content-addressed candidates, separate feature/qualification/evaluation evidence records and append-only stage checkpoints. A transformation identity is necessary but not sufficient for reusing a model fit. |
| Explicit-alternative construction | [`semantic_construction.py`](../../tests/auto_prompting/aprompt/semantic_construction.py) asks for a consequential question, alternative realizations and target-free support. It can use bounded observation probes, then records a selected realization or an explicit retain/unresolved disposition. [`construction_decision_policy.py`](../../tests/auto_prompting/aprompt/construction_decision_policy.py) adds opt-in operational decisions and action maps. It does not import the revision controller or evaluate learner utility. |
| Development revision | [`development_revision.py`](../../tests/auto_prompting/aprompt/development_revision.py) coordinates a bounded incumbent/challenger process. Proposer and assessor roles receive aggregate development outcomes; generation and technical repair receive feature-side requests. The default policy permits at most two challenger opportunities, two probes per opportunity and one technical repair. |
| Executable candidate bundles | [`candidate_realization.py`](../../tests/auto_prompting/aprompt/candidate_realization.py) materializes complete DataFrame-based candidates with their source, parent, mapping and runtime bindings. [`urban_realization.py`](../../tests/auto_prompting/aprompt/urban_realization.py) provides the point-cloud counterpart, including admitted numerical imports and static change-code checks. |
| Model-facing roles | [`semantic_llm.py`](../../tests/auto_prompting/aprompt/semantic_llm.py) and [`urban_llm.py`](../../tests/auto_prompting/aprompt/urban_llm.py) build structured role requests and parse responses. [`recording.py`](../../tests/auto_prompting/aprompt/recording.py) retains request/response provenance; [`api_budget.py`](../../tests/auto_prompting/aprompt/api_budget.py) manages shared reservations and settled usage. |
| Task runtimes | [`run_feature_modules.py`](../../tests/auto_prompting/run_feature_modules.py) supplies the ASHRAE runtime. [`run_urban_feature_modules.py`](../../tests/auto_prompting/run_urban_feature_modules.py) supplies Urban observation, qualification, materialization and RF-evaluation callbacks. These adapters own side effects; the generic controller does not import a learner or API. |
| Guarded execution and collection | [`supervise.py`](../../experiments/feature_workflow/supervise.py) executes an explicit subprocess job with durable status, resource/clock limits and preserved partial outputs. [`collect_results.py`](../../experiments/feature_workflow/collect_results.py) and [`collect_urban_results.py`](../../experiments/feature_workflow/collect_urban_results.py) read saved evidence without generating new features or training models. |

The earlier collective-review refinement is excluded from the active orchestrators and launch choices. Its [retired source snapshot](../../archive/collective_review/README.md) is preserved separately. Restoration is a distinct archival operation; it must not be confused with the development-revision module retained here.

## The four independently selected module recipes

The module runners use two explicit Boolean flags:

| Recipe | `construction` | `development_revision` | Meaning |
| --- | --- | --- | --- |
| Control | `false` | `false` | Evaluate the supplied frozen root candidate. |
| Construction | `true` | `false` | Form a realization from explicit alternatives using admitted feature observations, then evaluate it separately. |
| Revision | `false` | `true` | Use aggregate development outcomes to propose and compare bounded challengers through the ordinary builder. |
| Combined | `true` | `true` | Use the construction module to realize challengers requested by the outcome-aware controller. |

The construction-only path deliberately avoids importing the revision controller. In the combined recipe, hiding numerical scores from the construction roles does not make the overall method outcome-independent: the requested challenger was selected using outcomes. Neither optional module is the original statistical Phase 3 correction, and the module runners do not implicitly execute that stage.

## ASHRAE input-to-result path

1. The prepared-table and chronological-fold contracts remain in [`data.py`](../../experiments/ashrae/data.py). Raw extractor inputs, engineered learner inputs, row keys and target values are separate views.
2. [`context_provider.py`](../../experiments/ashrae/context_provider.py) prepares immutable supplied calendar/weather context from explicitly admitted exogenous columns. The [`shared_context_bindings.json`](../../experiments/ashrae/shared_context_bindings.json) schema specifies cache paths and columns. Context preparation is independent of which rows a later transform batch requests.
3. A frozen candidate or an explicitly selected refinement is qualified against row alignment, input preservation, fit/transform target boundaries, cache behavior and supplied-context immutability. [`qualify_semantic_candidate.py`](../../experiments/ashrae/qualify_semantic_candidate.py) connects these checks to module candidates.
4. [`development_feedback.py`](../../experiments/ashrae/development_feedback.py) constructs a pinned subprocess job for the common evaluator. [`run_refinement.py`](../../experiments/ashrae/run_refinement.py) supports base/reference conditions and explicitly supplied frozen extractors. It separates feature-statistics export from learner evaluation.
5. Inner fitting and early stopping determine the training length; a separate full-development refit is scored on the development window. [`evaluation.py`](../../experiments/ashrae/evaluation.py) owns these fits. Development evidence is distinct from later final-fold evaluation.
6. The bridge exports restricted column distributions to construction and aggregate metric evidence to the revision controller. Raw target rows, predictions and diagnostic directories are not passed to model-facing roles.

Legacy component handling is explicit in [`legacy_components.py`](../../experiments/ashrae/legacy_components.py), [`refinement_variants.py`](../../experiments/ashrae/refinement_variants.py), [`bp_transfer.py`](../../experiments/ashrae/bp_transfer.py) and [`reliability_transfer.py`](../../experiments/ashrae/reliability_transfer.py). These adapters preserve declared target units, component ownership and fitted-state boundaries when composing existing functions; they are not automatic feature discovery.

The [historical outer-refit recovery worker](../../experiments/ashrae/archive/README.md) preserves a separate, source-pinned recovery operation for one legacy interruption protocol. Its local preflight, completed state and result artifacts are not included in this repository; it is not a generic replacement for the development evaluator.

## SemanticUrban input-to-result path

The Urban runtime loads a pinned task/root candidate and its scene/query manifest, materializes an executable source bundle, qualifies its observation-only interface, computes features and runs a matched RF job through [`development_feedback.py`](../../experiments/semanticurban/development_feedback.py). The extractor receives full scene XYZ, RGB, intensity and query positions; query positions are alignment inputs, not predictors. Generated state remains local to the observed scene. Learner labels and validation metrics remain outside construction.

[`semantic_probe.py`](../../experiments/semanticurban/semantic_probe.py) supplies bounded target-free observation probes. [`construction_adapter.py`](../../experiments/semanticurban/construction_adapter.py) binds generic construction to Urban realization. The bridge checks dataset/query identities, source and mapping hashes, fixed learner settings, cache provenance and saved result compatibility before reusing evidence.

The later discovery code separates fresh formation from scoring:

- [`discovery_study.py`](../../experiments/semanticurban/discovery_study.py) freezes nominations and complete candidates under selected reasoning instructions. `--form` performs formation; `--evaluate` requires a matching cohort seal.
- [`seal_discovery_study.py`](../../experiments/semanticurban/seal_discovery_study.py) records the complete formation cohort before evaluation. [`discovery_repeats.py`](../../experiments/semanticurban/discovery_repeats.py) and [`sequential_discovery.py`](../../experiments/semanticurban/sequential_discovery.py) retain explicit generation and sequential-study identities.
- [`discovery_judgment.py`](../../experiments/semanticurban/discovery_judgment.py) prepares anonymous banks and records input-only judgments. [`discovery_construction.py`](../../experiments/semanticurban/discovery_construction.py) preserves the nominated question while applying explicit-alternative construction.
- [`discovery_revision.py`](../../experiments/semanticurban/discovery_revision.py) and [`discovery_revision_confirmation.py`](../../experiments/semanticurban/discovery_revision_confirmation.py) retain bounded outcome-guided revision and independent learner-seed confirmation.
- Paired-control modules such as [`chromatic_joint_control.py`](../../experiments/semanticurban/chromatic_joint_control.py), [`block_complementarity.py`](../../experiments/semanticurban/block_complementarity.py) and [`fixed_mtry_control.py`](../../experiments/semanticurban/fixed_mtry_control.py) implement deliberately selected diagnostic contrasts. Their filenames do not imply automatic stages in the generic pipeline.

These modules preserve source and study semantics for inspection. A generated candidate, a fixed manually composed control, a fresh formation draw and a repeated learner seed are different experimental objects.

## Entry points and configuration

Run commands from the repository root. Use an interpreter containing the dependencies for the selected operation; task runtimes can use separate interpreters recorded in their configuration. The launcher overview is [`launchers/README.md`](../../launchers/README.md).

```powershell
# Inspect module runner interfaces without API calls or training.
python tests/auto_prompting/run_feature_modules.py --help
python tests/auto_prompting/run_urban_feature_modules.py --help

# Print the ASHRAE module flags and declared paths; placeholders are not resolved artifacts.
python tests/auto_prompting/run_feature_modules.py --config tests/auto_prompting/profiles/ashrae_semantic_modules.yaml --plan

# Inspect the guarded job and standalone frozen-extractor evaluators.
python experiments/feature_workflow/supervise.py --help
python experiments/ashrae/run_refinement.py --help
python experiments/semanticurban/discovery_study.py --help
```

The module runners default to planning unless `--run` is explicit. The ASHRAE [`profile template`](../../tests/auto_prompting/profiles/ashrae_semantic_modules.yaml) requires a frozen root-candidate JSON, task profile, data, supplied-context artifact, bounded qualification fixture, target-free support inputs when construction is enabled, task/supervisor interpreters, shared/output directories and time limits. The corresponding [`launcher recipe`](../../launchers/configs/ashrae_semantic_modules.yaml) selects the four flag combinations.

These configurations are archival recipes, not ready-to-run public examples. Local datasets, prior candidates and context artifacts are intentionally absent. Some historical supervisors and the Urban module CLI enforce fixed, expired release ceilings in source; setting a later date in YAML does not remove those checks. Reusing their architecture for a new study requires an explicitly versioned execution policy and new qualified configuration, rather than silently bypassing a historical guard.

The frozen-extractor evaluator uses `--stage statistics` for observation summaries without learner fitting; `--statistics-only` remains a compatibility alias. `--stage fit` selects the training/evaluation path and is the default stage. Both require explicit `--plan` or `--run`; inspect `--help` for required input arguments. API credentials are inherited through the environment, not stored in candidate/configuration files. Live module calls additionally require `APROMPT_BUDGET_FILE` to name an existing shared budget ledger.

## Evidence boundaries and reproducibility

Feature evidence contains admitted observation summaries and computation receipts. Evaluation evidence contains named metric values and provenance. The record classes reject common outcome fields in feature-side packets, but structural checks cannot establish the truth of arbitrary natural-language claims. Task-specific static and runtime qualification remain necessary.

To reproduce a selected path, supply its exact root source/mapping, task/template/profile, input/cohort manifest, interpreter/packages, caller context, learner parameters and seed. Candidate hashes alone do not justify reuse across different cohorts, fitted state or learner settings. A complete saved fit can be reused for scoring; a failed or incomplete condition must remain distinguishable from a negative scientific result. Read-only collectors must not be used as a substitute for missing qualifications.

Generated extractors, response traces, API usage, metric files, feature matrices, datasets, model checkpoints and local job specifications are not part of this source archive. Historical filenames and fixed protocol constants in source document implemented behavior; they are not new experimental results. Keep credentials and local runtime configuration outside Git.

## Focused verification

The following bounded test modules exercise contracts and component boundaries. They do not require a full dataset or authorize API/training runs:

```powershell
python -m unittest tests.auto_prompting.test_candidate_realization_bundle tests.auto_prompting.test_semantic_construction tests.auto_prompting.test_semantic_llm tests.auto_prompting.test_semantic_revision_state_controller tests.auto_prompting.test_semantic_metric_objective
python -m unittest tests.energy_prediction.test_context_provider tests.energy_prediction.test_development_feedback tests.energy_prediction.test_prepare_semantic_observations
python -m unittest tests.semanticurban.test_development_feedback tests.semanticurban.test_discovery_study tests.semanticurban.test_discovery_judgment tests.semanticurban.test_discovery_revision
python -m unittest tests.test_semantic_construction_integration tests.test_semantic_runner_integration tests.test_urban_runner_integration tests.test_urban_scene_view_cache
```

Use focused module names. Broad discovery across the legacy `tests/` tree can encounter executable historical experiment scripts. Test definitions, schema checks and bounded fixtures verify implementation behavior; they do not establish methodological effectiveness.
