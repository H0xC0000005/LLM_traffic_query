# Experiment launchers

These launchers call the existing experiment scripts with explicit configurations.
They do not change experiment source, algorithms, feature call signatures, or
prompt templates. Numeric settings in the supplied configs are editable recipes;
the old VS Code entries were mutable working configurations, not a frozen record
of every paper run.

The root `launch_ppo_run_new.ps1` and `launch_ppo_eval.ps1` are the new wrappers.
The originals are preserved for reference as
[`launch_ppo_run_new_legacy.ps1`](archive/launch_ppo_run_new_legacy.ps1) and
[`launch_ppo_eval_legacy.ps1`](archive/launch_ppo_eval_legacy.ps1), retaining their
pre-refactor behavior and settings.

For the optional improvement modules and their information boundaries, see the
[improvement implementation guide](../docs/implementation/improvement_exploration.md).

## Start with a plan

Run these commands from the repository root in PowerShell. The launcher Python
needs PyYAML; each child uses its separately selected experiment interpreter.

```powershell
$launchPython = 'E:\anaconda3\envs\llm\python.exe'
Copy-Item launchers/configs/local.example.yaml launchers/configs/local.yaml
& $launchPython -m launchers.run --config launchers/configs/prompting.yaml --local launchers/configs/local.yaml --list
& $launchPython -m launchers.run --config launchers/configs/prompting.yaml --local launchers/configs/local.yaml --select energy-phase12 --plan
```

`--plan` is the default. It resolves matrices, arguments, dependencies, input
paths, and output declarations without starting experiment processes, importing
experiment modules, generating features, or writing run directories. It checks
argument names statically and reports missing inputs. It does **not** validate
the experiment's behavior, data schema, extractor compatibility, or numerical
results. `--list` prints expanded job IDs and stages.

Execution requires `--run` explicitly. For example, after reviewing the plan:

```powershell
& $launchPython -m launchers.run --config launchers/configs/prompting.yaml --local launchers/configs/local.yaml --select energy-phase12 --run
```

### Energy refinement in the improvement checkout

`ashrae_improve1_workflow.yaml` selects the reference or A contract recipe.
The former B-fixed/B-full collective-review flow is excluded from active code and
launch options; its exact source, templates, recipes and historical-result pointers
are archived under `temp_content/milestones/m2_improve1/B_archive_20261203T084740Z/`.
Its model, correction stage and task profile are explicit; select a single job
before running. A generated artifact's `runtime_bindings.json`
declares any caller-owned calendar/weather inputs. Missing transport metadata
must be resolved before opting into automatic context binding. Historical
extractors and their original cache behavior remain separate diagnostic controls.

The target-free context preparation has its own plan/run entry point:

```powershell
$pythonEnergy = 'E:\anaconda3\envs\energy_pred\python.exe'
$preparedData = 'tests/energy_prediction/dataset/ashrae-energy-prediction/processed_features/ashrae_train_cleaned_plus_manual_features'
$newContextDir = 'temp_content/ashrae_context_new_run'
& $pythonEnergy experiments/ashrae/context_provider.py --source-parquet $preparedData --bindings experiments/ashrae/shared_context_bindings.json --output-dir $newContextDir --plan
```

Replace `--plan` with `--run` to prepare fixed supplied calendar/weather tables.
Preparation reads only declared exogenous columns, retains calendar uncertainty
and existing weather missingness, and rejects conflicting known weather values.
It does not interpolate, generate features or train a learner. The manifest pins
table hashes and source provenance. Context is independent of learner query
selection and uses the already agreed supplied-input policy, which permits
calendar/weather information across chronological partitions.

`experiments/ashrae/run_refinement.py --condition custom` accepts a frozen
extractor/mapping plus `--context-bindings` and `--context-artifact`. It installs
independent context copies before each feature-fitting stage and checks that
generated code preserves them. A binding's column list specifies named fields;
the provider uses canonical column order. `--stage statistics` exports development
feature summaries with no learner fit (`--statistics-only` remains a compatibility
alias). `--stage fit` is the default training/evaluation stage. Full-cohort fitting retains its separate
run approval and resource checks. See the active improvement plan and handoff
under `temp_content/milestones/` for the released scope and measured evidence.

Credentials come from the launching shell. Prompting uses `OPENAI_API_KEY`;
the existing LLM-FE code requires `API_KEY` (the launcher supplies the inherited
`OPENAI_API_KEY` under that name when necessary). The launcher does not automatically
load the repository's `.env` file. Keep credentials out of YAML and arguments.

## Supplied configurations

| Config | Jobs and coverage |
| --- | --- |
| `prompting.yaml` | `energy-phase12`; `tsc-main-phase12-*`, `tsc-single-phase12-*`, `tsc-nonorm-phase12-*` over four scenarios; standalone `phase3-correction`. All use existing `--non-interactive` behavior. |
| `energy.yaml` | Six independent CV jobs: `energy-none`, `energy-expert`, `energy-rank2`, `energy-rank4`, `energy-rank5`, `energy-rank25`. Each runs the existing four-fold loop. Prepared Parquet data is required. |
| `ashrae_revision.yaml` | One fixed fourth-fold comparison on the archived labeled Parquet. `ashrae-base-final` and `ashrae-human-*-final` use the same seed. `ashrae-proposed-development` exports correction statistics, and `ashrae-proposed-final` fits raw and engineered views with the same frozen additions. |
| `ashrae_generation.yaml` | `ashrae-terra-phase12` generates topics, plans, and an extractor under the revised input contract. `ashrae-terra-phase3` applies one statistical correction to the explicitly selected generation run and development feature summaries. Both jobs default to Terra at medium reasoning effort. The Phase 1+2 job accepts `phase12_job_id`, `phase12_model`, and `phase12_reasoning_effort` overrides for an explicitly named comparison run. |
| `semanticurban_pilot.yaml` | `semanticurban-specialist-fit` runs an initial paired random-forest fit on one or two explicitly selected official training scenes. Set `semanticurban_root`, `semanticurban_scenes` (comma-separated), and `python_semanticurban` before planning. |
| `semanticurban_generation.yaml` | `semanticurban-sol-phase12` generates topics, plans, and a proposed point-feature extractor with Sol at high reasoning effort. `semanticurban-sol-phase3` corrects the selected generation snapshot using explicitly supplied feature-statistics files and its saved task variables. |
| `semanticurban_generated_validation.yaml` | Run one local generated-feature stage with reviewed extractor and mapping hashes. Stages cover replay, throughput, statistics, timing, and matched forest scoring on the fixed development manifest. A provenance-checked scene feature cache supports reuse across statistics and matched scoring. |
| `semanticurban_official_test.yaml` | Score the three saved 420,000-point forests on a pinned common sample across all 30 official test scenes. Requires the matching interpreter and test-manifest hash; performs no fitting, feature generation or correction. |
| `tsc.yaml` | `tsc-train-<scenario>-<method>` and `tsc-eval-<scenario>-<method>`: 80 PPO trainings plus 92 evaluations, including rule controllers and both ablations. |
| `tsc_existing_eval.yaml` | One `tsc-existing-eval` job for an existing checkpoint; no training dependency. Supply `checkpoint`, optional `meta`, and the matching expert `extractor` when applicable. |
| `llmfe.yaml` | `llmfe-gpt-3.5-turbo`, `llmfe-gpt-4.1-mini`, `llmfe-gpt-5.4-mini`: candidate searches only, using the existing energy LLM-FE runner. |

TSC scenario IDs are `22L22L`, `2L3S23O`, `3232sk`, and `3LR23LR2`.
Main methods are `brp`, `brq`, `bu`, `erp`, `erq`, `eu`, `lb-a/t/f/p`,
`lo-a/t/f/p`, `ft`, `fa`, and `mp`. Ablations are `sa_p/q/u` and `ns_p/q/u`.
The last two groups select feature versions generated by the corresponding
ablation; they are not inference-time feature-zeroing switches.

Examples below only print plans:

```powershell
& $launchPython -m launchers.run --config launchers/configs/energy.yaml --local launchers/configs/local.yaml --select 'energy-*' --plan
& $launchPython -m launchers.run --config launchers/configs/tsc.yaml --local launchers/configs/local.yaml --select tsc-eval-22L22L-eu --plan
& $launchPython -m launchers.run --config launchers/configs/tsc.yaml --local launchers/configs/local.yaml --select 'tsc-eval-*-sa_*' --plan
& $launchPython -m launchers.run --config launchers/configs/llmfe.yaml --local launchers/configs/local.yaml --select llmfe-gpt-4.1-mini --plan
```

`--select` accepts job-ID wildcards and may be repeated. Selecting an evaluation
job also selects its training dependency automatically. These are jobs in a new
run, so selecting an evaluation does not reuse a previous run's checkpoint.
Rule-controller evaluations have no training dependency. No selection means all
jobs in that config; use a selection for a focused run.

For an existing checkpoint, use `tsc_existing_eval.yaml` instead of the matrix's
train/evaluate pair. For an expert checkpoint, provide the exact compatible
extractor through local variables, for example:

```yaml
variables:
  checkpoint: 'E:/runs/model.pt'
  extractor:
    path: 'E:/runs/inputs/extractor.py'
    symbol: tsc_isolated_intersection_feature_vector
```

Planning warns, and execution stops, if a checkpoint's sidecar identifies an
expert add-on but no extractor was selected. The sidecar is recorded with the
inputs. This does not infer that an arbitrary selected extractor is semantically
compatible; the version still needs to match the checkpoint.

`--jobs` sets the maximum concurrent child processes and defaults to `1`. Increase
it only to fit the available GPU memory, CPU/RAM, and API budget; the scheduler
does not allocate those resources. For example, append `--jobs 2 --run` after
reviewing the selected plan. Dependent jobs still wait for their inputs, and a
failed parent blocks its dependent jobs.

PowerShell entry points call the same launcher. Set
`EXPERIMENT_LAUNCHER_PYTHON` or pass `-PythonExe` to select the launcher runtime:

```powershell
.\launch_experiment.ps1 -Config energy -Select energy-expert -PythonExe $launchPython
.\launch_ppo_run_new.ps1 -Select tsc-train-22L22L-bu -PythonExe $launchPython
.\launch_ppo_eval.ps1 -Checkpoint 'E:/runs/model.pt' -ExtractorPath 'E:/runs/inputs/extractor.py' -PythonExe $launchPython
```

These wrappers plan by default; `-Run` executes. The generic wrapper automatically
uses `launchers/configs/local.yaml` when present. The new VS Code entries
**Experiment launcher: plan** and **Experiment launcher: run selected** likewise
use that local configuration and prompt for a config and job selection. Old
debug entries remain available. The legacy expert-feature flag is omitted.

## Settings and feature selection

`--local` deep-merges a machine-specific YAML mapping into the config. Put machine
paths in `configs/local.yaml`, starting from `local.example.yaml`. Mapping values
merge recursively; lists, including `jobs`, are replaced as a whole. `--var`
overrides a top-level variable and may be repeated; values are JSON scalars or
plain text. Use `--local` for nested settings.

```powershell
& $launchPython -m launchers.run --config launchers/configs/tsc.yaml --local launchers/configs/local.yaml --select tsc-train-22L22L-eu --var training_profile=current_launcher50 --var device=cpu --plan
& $launchPython -m launchers.run --config launchers/configs/energy.yaml --local launchers/configs/local.yaml --select energy-expert --var 'expert_extractor=E:/features/energy_extractor.py' --plan
```

Without interpreter overrides, child interpreters default to the launcher Python.
The local example selects the existing `sumo`, `energy_pred`, `llm`, and `llmfe`
environments and `E:/Sumo`. `SUMO_HOME` is supplied to TSC children.

Expert jobs snapshot their explicitly selected extractor, plus its mapping when
available. A child-only lazy import finder supplies that snapshot when unchanged
experiment code naturally imports `expert_feature_extractor`. It preserves the
original import order and call sites and does not replace a source file in the
repository. TSC evaluation receives the training job's same extractor snapshot.

The selected module must already implement the callable and data/schema contract
expected by the downstream script. The launcher checks a declared function name
statically; it does not adapt generated signatures, data columns, return layouts,
or caches. Newly generated energy extractors may still require manual integration.

For a regenerated TSC representation, override `variables.extractors` in the
local config, choosing the matching scenario and `full`, `single_agent`, or
`nonorm` variant:

```yaml
variables:
  extractors:
    22L22L:
      full:
        path: 'E:/features/corrected_tsc.py'
        mapping: 'E:/features/expert_feature_mapping.yaml'
        symbol: tsc_isolated_intersection_feature_vector
```

The shipped config selects saved local versions. Some prompting runs and maps
are ignored or external, so a fresh Git checkout may lack these inputs. A
mapping must belong to the selected code revision; do not substitute a mapping
from another run.

## Statistical correction remains an explicit handoff

Phase 1+2 writes an extractor and mapping. Run downstream diagnostics with that
version, then select the exact expert/baseline distribution CSVs and matching
task variables for `phase3-correction`. The launcher does not choose a latest CSV
or infer which representation a report describes.

```powershell
& $launchPython -m launchers.run --config launchers/configs/prompting.yaml --local launchers/configs/local.yaml --select phase3-correction --var 'phase12_run_dir=E:/runs/phase12/result' --var 'expert_stats_csv=E:/reports/expert.csv' --var 'baseline_stats_csv=E:/reports/baseline.csv' --var 'phase3_task_vars=E:/runs/phase12/inputs/task_vars.yaml' --var 'baseline_feature_description=E:/features/baseline_semantics.yaml' --plan
```

The `__SET_...` defaults allow planning but prevent executing phase 3 until the
inputs are supplied. TSC's baseline description is available in
`tests/auto_prompting/templates/tsc_scene_encoder_feature_blocks_semantics.yaml`.
Use matching energy semantics for energy correction. The complete energy
distribution-report handoff has not been added. Main/single-agent features retain
the correction step; no-normalization features skip it and use the dedicated
ablation prompts. Install/select the corrected version before final verification.

LLM-FE's frozen-candidate final evaluation has not been added either. Its search
jobs do not by themselves reproduce the paper's final fourth-fold comparison.

### Revised ASHRAE handoff

Start by resolving `ashrae-base-final` and the required `ashrae-human-*-final` jobs with `--plan`. For `ashrae-proposed-development`, set `development_extractor` and `development_mapping` to the matching Phase 1+2 outputs. The launcher normalizes the mapping in the LLM environment and runs the development evaluation in the energy environment. Supply that job's `baseline_stats`, `expert_stats`, and `baseline_description` artifacts to `ashrae-terra-phase3` as `baseline_stats_csv`, `expert_stats_csv`, and `baseline_feature_description`. Set `phase12_run_dir` and `phase3_task_vars` to the original generation run and its task variables. Review the correction and select the verified extractor and its matching mapping with `final_extractor` and `final_mapping` before planning `ashrae-proposed-final`. The job settings and metrics record the selected windows, learner settings, and source artifacts.

If an extractor exposes optional inputs, pass the applicable settings as a JSON object in `development_extractor_options` or `final_extractor_options`. Match the options to both the selected extractor's signature and the forecast input policy. The evaluator records them with the run settings and logs when feature extraction and LightGBM fitting begin.

For the historical four-fold expert control, use `ashrae_legacy_replication.yaml`.
It invokes the original CV trainer with its recovered settings and snapshots the
selected legacy extractor. Supply `legacy_replication_results` as a distinct,
short absolute directory under `launch_runs/`: the original model and TensorBoard
filenames can exceed Windows path limits inside the usual nested job directory.
The launcher logs and source provenance remain in the standard study/job tree,
and its declared output artifacts point to the short native result directory.
This changes the output location only; it does not adapt feature behavior or
force the archived number of boosting rounds.

`ashrae_legacy_replication_resume.yaml` records the qualified recovery for this
study's interrupted fourth outer refit. It requires the exact failed-job inputs,
completed fold artifacts and actual saved stopping selection. Its adapter runs
the original source statements in a fresh process and consolidates verified
earlier outputs with the new refit, preserving the failed attempt. The adapter
and inputs are snapshotted with the recovery job. This recipe is for that pinned
partial study; a fresh four-fold study uses the original recipe above.

## Independent semantic feature modules

`ashrae_semantic_modules.yaml` exposes `ashrae-semantic-control`,
`ashrae-semantic-revision` (module 3 only), `ashrae-semantic-construction`
(module 2 only), and `ashrae-semantic-combined` (3+2). The materialized study
profile has independent `construction` and `development_revision` booleans.
With construction disabled, the driver never imports or calls module 2.
Select revision first, then diagnose construction independently from the same
frozen common root, then run the declared combination. No job depends on or
automatically launches another recipe, root generation, or an extra training arm.

```powershell
& $launchPython -m launchers.run --config launchers/configs/ashrae_semantic_modules.yaml `
  --local launchers/configs/local.yaml --select ashrae-semantic-revision --jobs 1 `
  --var semantic_root_candidate=E:/path/to/frozen/common_root/candidate.json `
  --var semantic_api_budget_file=E:/path/to/study/api_budget.json `
  --output-root launch_runs/semantic_modules --plan
```

Review the resolved job before replacing `--plan` with `--run`. The default is
plan only; the generic launcher's `--run` without `--select` executes all four
jobs. The API ledger is passed explicitly as `APROMPT_BUDGET_FILE`; usage goes
to each job's `usage.jsonl`. `semantic_shared_dir` defaults to `${run_dir}/shared`
and can identify the same compatible saved evaluations in later selected jobs.
For combined initialization, set `semantic_construction_initial` to the exact
selected module-2 candidate JSON to request reuse; its empty default performs
the declared combined construction instead of selecting an earlier winner.

For construction-enabled recipes, also set `semantic_construction_observations`
and `semantic_construction_observation_manifest` to the prepared target-free
support sample and its provenance. These differ from `semantic_fixture`, which
checks execution and may have narrow population coverage. The current study's
4,096-row support sample spans meter, primary use and month; its stratified
counts do not estimate population frequencies. Observation probes use the energy
interpreter, return aggregates only, and receive neither labels nor learner
results. Disabled construction does not consume these optional settings.

For direct use, copy `tests/auto_prompting/profiles/ashrae_semantic_modules.yaml`,
fill its placeholders, set `APROMPT_BUDGET_FILE`, and invoke
`run_feature_modules.py --config <profile.yaml> --plan` or explicitly `--run`.
The reusable profile leaves dates unset; this launcher's fixed due/start cutoffs
apply only to the 3-4 December 2026 overnight authorization. A later release
must supply its applicable dates and supervisor policy.

These recipes compare complete representations on the fixed ASHRAE development
split and `base_plus` arm. Module 3 admits only named aggregate task feedback;
standalone module 2 remains outcome independent within its run. Results support
conditional comparisons from one common root, not an untouched-holdout claim or
a general advantage over ordinary feature search. Statistical correction remains
the separately declared distribution-review opportunity, distinct from module 3.

## SemanticUrban development recipes

`semanticurban_generation.yaml` runs Phase 1+2 and Phase 3 as separately selected
jobs. Defaults retain four experts. To plan a six-expert generation, override
`phase12_job_id=semanticurban-sol6-phase12` and `phase12_num_experts=6`. Task
variables and shared templates otherwise stay the same. Set `urban_api_usage_log`
to `${job_dir}/api_usage.jsonl` to record provider usage and returned search actions
without prompt text or credentials. Unknown billing and transport retries remain
unknown. UTF-8 child output avoids Windows console failures on generated text.

For Phase 3, supply the exact generation directory, its task variables, and the
matching development summaries. The opt-in `phase3_reuse_unchanged=true` preserves
the qualified assembled source and mapping byte for byte only when every expert
retains its code and all saved expert records are identical. A changed record
requires assembly and qualification. The default remains the previous assembly
path. `assembly_reuse.yaml` records the decision and artifact hashes.

`semanticurban_generated_validation.yaml` provides separately selected replay,
throughput, statistics, and matched-learner stages for an explicitly pinned
extractor. Statistics and matched runs share verified feature caches; reuse
requires exact observations, ordered query IDs, columns, implementation,
environment, and matrix digest. Reuse does not supply labels or learner scores
to the experts.

`semanticurban_training_scale.yaml` fits base, base + Thomas, and base + the
frozen four-expert design on the common 420,000-point development sample. It
requires the expanded sample-manifest hash and preserves the original 48,000
training IDs and 247,827 validation IDs. Eligible archived matrices may be imported
read-only after their complete provenance matches. The runner saves all three
forests, learner-only timings, per-scene confusion counts, and pooled scores.
The recipe does not acquire data or select official test points. Review the
resolved plan and obtain the required run release before execution.

`semanticurban_official_test.yaml` reuses the three saved forests and frozen
four-expert extractor from that fit. Supply the matching `python_semanticurban`
and `urban_test_samples_sha256` variables after the test sampling policy and
input manifest have been frozen. The scoring-only runner verifies saved-model,
feature, environment and official-split provenance, then scores the same query
IDs for all arms with full observed scene context. It writes per-scene
predictions, confusion matrices, pooled metrics and preparation/scoring costs
into a distinct run directory, with a separate feature cache. Data acquisition
and authorization are handled by the governing study plan; this launcher does
not download inputs, fit models or revise features.

## Configuration and run records

Configs use `version: 1`, an arbitrary `variables` mapping, optional shared
`defaults`, and a `jobs` list. A job declares `id`, `stage`, `script`, optional
`python`/`cwd`/`env`, and an `args` mapping. Boolean `true` emits a flag;
`false`/`null` omits it; a scalar emits a flag/value pair. A `matrix` expands the
Cartesian product of its list-valued dimensions.

`${repo}`, `${run_dir}`, `${job_dir}`, interpreter variables, and matrix values
can appear in strings. Nested lookups such as `${scenarios.${scenario}.tls_id}`
select scenario-specific values. `inputs` lists files/directories to record;
`outputs` maps artifact names to `{path: ...}` or `{glob: ..., one: true}`.
Outputs are required unless `required: false`. Artifact references such as
`{from_job: tsc-train-22L22L-eu, artifact: checkpoint}` resolve after the producer
completes and create a dependency automatically. `depends_on` can add an explicit
dependency.

Plans show the actual child-wrapper `command`, its `entry_spec`, and the underlying
`experiment_command`. Running the latter directly bypasses extractor selection.
`wall_timeout_seconds` bounds a child process tree; a timeout records failure and
keeps any partial experiment outputs for inspection. It does not constitute a
successful scientific result. Ctrl+C stops active child process trees.

`yaml_inputs` declares a source YAML and overrides to materialize beneath the
job's input directory. Prompting uses this to substitute only the selected
scenario in a per-run task configuration; original templates remain unchanged.

Actual runs create a unique directory under `launch_runs/` by default; change
this with `--output-root`. The directory contains the resolved plan, original
config snapshot, aggregate status, and one directory per job. Job records include
`resolved.json`, `status.json`, `stdout.log`, `stderr.log`, successful
`artifacts.json`, and snapshots/hashes of file inputs. Directory inputs record
their paths rather than copying whole datasets. Local config provenance is
recorded without copying the local file; environment values are not written to
the job settings. Experiment-native outputs remain under each job directory.
SUMO network, route, and additional files named in supplied `.sumocfg` inputs are
also checked and recorded. Experiment scripts are hashed; their source is not
modified. The temporary methodology map remains under ignored `temp_content/`.
