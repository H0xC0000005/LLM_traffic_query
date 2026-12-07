# Feedforward feature-study implementation

This branch preserves the implementation of a closed research study. It extends the original staged feature workflow with explicit formation variants, frozen historical-case inputs, matched point-cloud evaluation, prospective selection and durable recording. This document explains the code and its contracts; it does not publish working logs, generated programs, measured results or trained models.

The code is an archival implementation, not a claim that any formation recipe is empirically successful. See the [launcher guide](../../launchers/README.md) for the earlier configurable ASHRAE, SUMO and SemanticUrban entry points. The [legacy ASHRAE recovery worker](../../experiments/ashrae/archive/README.md) also preserves the checkpoint-resume entry point referenced by its launcher profile. The separate `rework_improve1` branch preserves the earlier adaptive construction/revision exploration; that controller is not the default mechanism here.

## Input-to-output path

1. Define the task, available observations and existing base features. Select one formation recipe and freeze any admitted historical cases before generating features.
2. Use the existing topic, individual-plan, code and assembly orchestrators to produce a complete supplementary extractor and ordered column mapping. The wrapper supplies four experts, each responsible for one to four scalar outputs.
3. Qualify the generated program and compute aggregate feature statistics without opening labels or fitting a learner. Submit one statistical-correction opportunity through the existing Phase 3 orchestrator. Freeze the corrected code, mapping and provenance.
4. If testing a limited-evaluation policy, freeze anonymous banks and their judged/uniform shortlists before observing candidate utility.
5. Materialize feature pages, fit the common learner and score the frozen validation rows. Select within the declared pairs using the primary learner seed, then confirm retained sources with the remaining seeds.
6. Perform any separately declared complete-bank audit afterward. Read saved outcomes through independent collectors; do not return audit utility to formation.

A fresh complete extractor starts with the common base feature meanings. It does not automatically append an earlier hand-composed expert collection.

## Source map

| Code | Responsibility |
| --- | --- |
| [`aprompt/laststand_generation.py`](../../tests/auto_prompting/aprompt/laststand_generation.py) | Construct recipe-specific task/templates; run original formation/correction orchestrators; validate output allowance; record exact transports. |
| [`run_laststand_generation.py`](../../tests/auto_prompting/run_laststand_generation.py) | Per-extractor `phase12` and `phase3` command-line entry points, each with a non-executing `--plan` mode. |
| [`laststand_generate_batch.py`](../../experiments/feature_workflow/laststand_generate_batch.py), [`laststand_correct_batch.py`](../../experiments/feature_workflow/laststand_correct_batch.py) | Preserve the fixed multi-draw study schedule and correction barriers. These expect the original local frozen-input layout. |
| [`laststand_data.py`](../../experiments/semanticurban/laststand_data.py) | Expand an existing scene/query manifest while preserving its earlier queries and unchanged validation records. |
| [`laststand_eval.py`](../../experiments/semanticurban/laststand_eval.py) | Freeze provider plans; materialize/verify pages; export observation statistics; fit, persist, score and aggregate RF models. |
| [`laststand_shortlist.py`](../../experiments/feature_workflow/laststand_shortlist.py) | Freeze selection criteria and anonymous candidate banks; admit only qualified code, meanings and aggregate observations; record a blind ranking. |
| [`laststand_peer.py`](../../experiments/semanticurban/laststand_peer.py), [`laststand_peer_worker.py`](../../experiments/semanticurban/laststand_peer_worker.py) | Adapt the native LLM-FE evolutionary search to the scene interface and matched external evaluator; preserve resumable search state. |
| [`laststand_peer_endpoints.py`](../../experiments/semanticurban/laststand_peer_endpoints.py) | Freeze retained prefix sources and confirm them at additional learner seeds, reusing shared sources. |
| [`laststand_peer_lock.py`](../../experiments/semanticurban/laststand_peer_lock.py) | Kernel-backed exclusive preparation publication for a feature identity. |
| [`laststand_guard.py`](../../experiments/feature_workflow/laststand_guard.py) | Execute a pinned command under memory, disk and wall-time guards with durable status and partial-output preservation. |
| [`api_budget.py`](../../tests/auto_prompting/aprompt/api_budget.py), [`recording.py`](../../tests/auto_prompting/aprompt/recording.py) | Optional durable pre-request budget reservations and immutable request/response recording. |
| [`laststand_collect.py`](../../experiments/feature_workflow/laststand_collect.py), [`laststand_peer_aggregate.py`](../../experiments/semanticurban/laststand_peer_aggregate.py), [`laststand_costs.py`](../../experiments/feature_workflow/laststand_costs.py) | Read saved results, verify metric arithmetic/provenance and count work without generating features, fitting models or issuing API requests. |
| [`laststand_formation_audit.py`](../../experiments/feature_workflow/laststand_formation_audit.py), [`laststand_information_audit.py`](../../experiments/feature_workflow/laststand_information_audit.py), [`laststand_correction_audit.py`](../../experiments/feature_workflow/laststand_correction_audit.py) | Inspect admitted inputs, formation choices, source boundaries and before/after correction artifacts. Static checks complement runtime qualification. |

The [source-only harness archive](../../archive/laststand_harness/README.md) preserves the additional study coordinators, window workers, claims, collectors and their fixtures. Its scripts retain their original layout assumptions; they are not installed entry points and must not be executed in place.

## Formation and information contracts

The four recipe identifiers are `ordinary`, `contrast`, `semantic_cases` and `outcome_cases`. All share the baseline meanings, raw-observation interface, cache rules and output allowance.

- `ordinary` uses the existing topic-to-plan-to-code sequence with explicit common contracts.
- `contrast` additionally asks for a task-relevant distinction the baseline leaves implicit, a meaningful alternative reference/context/encoding, supporting assumptions and remaining uncertainty. Alternatives are compared through reasoning, not separate learner fits during formation.
- `semantic_cases` adds historical design descriptions to the contrast recipe, with explicit performance records withheld.
- `outcome_cases` uses the same cases and ordering, adding each case's `outcome` mapping. This is a historical performance-informed prior, not feedback from the newly generated extractor.

Case records require `case_id`, `task_family`, `recipient_meanings`, `observation_conditions`, `proposed_relationship` and `realization`. `outcome_cases` additionally requires an `outcome` dictionary. `case_view()` deliberately copies only the admitted fields. Both variants can retain historical contextual conditions; withholding the `outcome` dictionary does not remove the influence of how a historical bank was curated. Do not describe the outcome difference as only a numeric score if that mapping also includes evaluation scope or learner context.

Initial formation receives task/scenario and input descriptions, not raw data rows, labels, current utility or learner internals. Planning and assembly can use web references. The generated extractor then receives raw scene observations. Phase 3 receives aggregate observation statistics; this is one target-free numerical-feedback opportunity, not a learner-score refinement loop.

The runtime function is:

```python
def extract_expert_features(points, colors, intensity, query_indices, *, cache=None):
    # Return a finite real matrix of shape (len(query_indices), D).
    ...
```

`points` is aligned XYZ in metres, `colors` is RGB, and `intensity` is the supplied return intensity. Query indices select output rows and must not become predictors. Inputs are read-only. A fresh mutable scene-local cache is reused across arbitrary subsets/chunks from that same scene; `cache=None` and empty queries must also work. Output width/order is fixed and agrees with the mapping. No labels, scan identifiers, filesystem access or learner predictions belong in the extractor.

## Entry points and local inputs

Run module commands from the repository root using a task environment with NumPy, SciPy, pandas, scikit-learn, joblib, psutil, PyYAML, Jinja2 and the OpenAI SDK as required by the selected component. The native peer uses the vendored implementation under `tests/energy_prediction/LLMFE`. API credentials are inherited through `OPENAI_API_KEY`; they do not belong in command arguments, checked-in YAML or documentation.

The following commands inspect interfaces or resolved formation information without submitting a request:

```powershell
python tests/auto_prompting/run_laststand_generation.py --help
python tests/auto_prompting/run_laststand_generation.py phase12 --variant ordinary --output-dir launch_runs/example/formation --plan
python -m experiments.semanticurban.laststand_eval --help
python -m experiments.semanticurban.laststand_peer --help
```

For case recipes, add `--case-bank local_inputs/historical_cases.json` to the formation command. That file must contain independently sourced, declared historical inputs; no actual historical bank is distributed here. Removing `--plan` from `phase12` executes formation and can make paid API requests.

After qualified feature statistics exist, the correction entry point is:

```powershell
python tests/auto_prompting/run_laststand_generation.py phase3 --phase12-dir launch_runs/example/formation --expert-stats local_inputs/expert_stats.csv --baseline-stats local_inputs/baseline_stats.csv --baseline-description local_inputs/baseline_description.yaml --output-dir launch_runs/example/correction --plan
```

The plan command checks input records. Removing `--plan` executes correction. Use a new output directory; completed or partial paid work is not silently overwritten. `--replay-transport` can replay exact successful requests into a new continuation directory, but a changed request hash is rejected. `--allow-uncertain-retry` is an explicit retry decision, not permission to treat an uncertain prior request as free.

### Evaluation stages

The evaluator separates operations through `--stage`:

| Stage | Required local inputs and behavior |
| --- | --- |
| `sample` | `--dataset-root`, `--prior-manifest`, `--manifest`; creates the nested training-query manifest, preserving validation IDs. `--points-per-scene` controls expansion. |
| `plan` | `--dataset-root`, `--manifest`, `--arms-json`, `--output-dir`, `--cache-root`; freezes a plan. `--seeds` sets a comma-separated seed list; optional `--legacy-plan` permits checked reuse. |
| `materialize` | `--plan`, `--arm`, `--role fit` or `score`; computes or verifies immutable feature pages. |
| `stats` | `--plan`, `--arm`; exports permitted observation-only summaries from prepared score-role pages, without fitting a learner. |
| `fit` | `--plan`, `--arm`, `--seed`; trains and saves the model. |
| `score` | Same selectors; loads the saved model and evaluates the fixed score-role rows. |
| `aggregate` | `--plan`; reads saved outcomes without fitting or generating. |

Arm JSON accepts `base`, `thomas`, `generated` and `peer` kinds. A generated arm requires `id`, `source` and `mapping`; a peer arm requires `source` and ordered `columns`, with its function defaulting to `modify_features`. Provider source/mapping hashes can be required explicitly. The common base is always supplied by the evaluator; the providers return supplementary measurements only.

The archival profile validates the official train/validation scene partition and fixed validation sample. It selects expanded training queries from nonzero-label eligibility, not class-dependent sampling. Full observed context remains available. Its RF settings are centralized as 32 trees, `max_features='sqrt'`, `n_jobs=1`; different input widths consequently produce different split-candidate counts. Do not call a profile/data/learner change a matched replay.

## Prospective banks and native peer

`laststand_shortlist` has three subcommands: `protocol --output`, `freeze --study --spec --manifest --draw --output`, and `judge --bank --output`. `protocol` writes criteria and recorded seeds. `freeze` requires exact corrected-source, mapping, qualification and observation-statistics bindings. `judge` makes one API-backed ranking of anonymous whole designs and cannot edit the features or request a score. The uniform two-source comparison is fixed independently. Pair selection uses primary-seed utility only; exact ties use lexical candidate ID. Confirmation seeds do not reselect sources, and later full-bank audit does not revise the policy.

`laststand_collect --quality` is gated by closed formation plus a hash-consistent `UTILITY_RELEASE.json` binding all banks and policies. Merely closing generation does not release utility inspection. Default collection is status-only. Active `guard.json` records are not an exhaustive inventory of all worker types.

The native peer retains its island/program buffer, prompt construction, score registration and evolutionary revision mechanism. The adapter changes the scene function interface and external evaluator. It permits up to 32 labelled **training** examples, of which at most ten are sampled into a request, and no validation-label examples. The runtime feature program still receives observations only. The peer is text-only; expert planning/assembly can use web tools. Its added-column cap differs from the four-expert allowance. These are complete-workflow profiles, not an isolated test of one feedback arrow.

`make_contract()` freezes the common evaluation-plan and historical-bank identities, search/learner seeds, generated-attempt allowance, prefix budgets and resource limits. After a valid local contract file exists, inspect it with `python -m experiments.semanticurban.laststand_peer --contract local_inputs/peer_contract.json --plan`; this reads the supplied contract and native-source identities without submitting a request. `laststand_peer --run --contract ...` requires an explicitly released contract and the shared budget/usage environment. `laststand_peer_endpoints --contract ...` freezes retained-prefix sources without fitting; `--run` performs their additional-seed confirmations. The aggregate collector checks prefix source identities and separates attempted proposals, valid evaluations, physical fits, duplicate reuse and shared bootstrap work.

## Integrity, costs and resumption

Frozen plans bind source bytes, mapping, versions, sample manifests, observation arrays, row identities and feature columns. Feature pages store row IDs, metadata and matrix checksums; loaders reject wrong alignment, widths, types or nonfinite values. Scene observation views are stable across query chunks. Model persistence uses lossless joblib compression and atomic publication. The preparation writer lock prevents competing native workers from publishing the same feature identity; process death releases the kernel lock.

API budgeting is opt-in through `APROMPT_BUDGET_FILE`, `APROMPT_USAGE_LOG` and optionally `APROMPT_STOP_FILE`. Initialize a local ledger with `initialize_budget()` before enabling it. Accounting uses explicit conservative rates and pre-request reservations, not a provider balance/billing interface. Failed or uncertain submissions retain their reservations until a documented reconciliation. Exact successful response replays are deduplicated.

The resource guard accepts a JSON spec with an absolute executable in `argv`, checkout-local `cwd` and `output_root`, optional environment/stop marker, and finite memory/disk/wall-time limits. Inspect it with `python -m experiments.feature_workflow.laststand_guard local_inputs/job.json --plan`. Running the guard starts the command and records durable status. It does not silently retry failures, lower the dataset size or change the learner. Stop requests prevent further dispatch and are checked at bounded worker boundaries; completed pages/models remain usable. A mid-fit interruption is not an incremental RF checkpoint.

Saved-only collectors are:

```powershell
python -m experiments.feature_workflow.laststand_collect --study local_study --output launch_runs/collection/status.json
python -m experiments.feature_workflow.laststand_costs --study local_study --output launch_runs/collection/api_costs.json
python -m experiments.semanticurban.laststand_peer_aggregate --contracts local_inputs/peer_contract.json --output launch_runs/collection/peer.json
```

Collectors do not issue requests or train. They require the relevant local records. Treat historical experience acquisition, feature preparation, API work, selection fits, confirmation and research audit as separate costs. Summed component elapsed times under concurrency are not CPU-seconds or a controlled end-to-end timing benchmark; enclosing guard and inner component times overlap.

## Tests and archival limitations

Targeted offline checks are under `tests/semanticurban/test_laststand*.py`, `tests/test_laststand*.py`, the `test_laststand_*` modules in `experiments/feature_workflow`, and the API/generation/recording tests under `tests/auto_prompting`. For example:

```powershell
python -m unittest tests.semanticurban.test_laststand tests.semanticurban.test_laststand_peer tests.semanticurban.test_laststand_peer_aggregate tests.semanticurban.test_laststand_peer_lock tests.test_laststand_guard tests.test_laststand_collect tests.test_laststand_shortlist tests.test_laststand_costs experiments.feature_workflow.test_laststand_correct_batch experiments.feature_workflow.test_laststand_correction_audit experiments.feature_workflow.test_laststand_information_audit tests.auto_prompting.test_api_budget tests.auto_prompting.test_laststand_generation tests.auto_prompting.test_recording -q
```

Avoid indiscriminate discovery of legacy experiment files: the repository also contains executable experiment scripts. The archival harness has additional isolated fixtures described in its README.

This publication includes source and synthetic test fixtures only. Data, generated extractors, historical measured cases, frozen runtime records, model weights, results, requests/responses and logs remain local/ignored. The fixed twelve-identity generation controller hard-pins the original historical-bank hash, and downstream study controllers expect that study's receipt schemas. They intentionally cannot reconstruct an old study from a fresh clone without its separately retained inputs. Use the per-extractor interface with explicitly supplied new inputs for a new study; do not delete provenance checks to make a historical controller run.
