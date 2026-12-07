# Source-only archived study harness

These files preserve the additional implementation used to coordinate the feedforward study. They are source and synthetic fixtures, not an execution log or a packaged study: no data, generated extractor, historical-result case bank, private protocol JSON, runtime state, model or measured-result file is included.

## Layout and use boundary

The original scripts lived under `temp_content/milestones/<study>/`, with `urban/` and `costs/` subdirectories. Many derive the repository root from that depth, resolve sibling helper imports, and read/write state relative to their own directory. **Do not execute them directly from `archive/laststand_harness/`.** Their relative root calculation would point to the wrong location, and the required private records are absent.

For maintenance or isolated fixture testing, copy the source tree into an ignored local `temp_content/milestones/<study>/` directory, preserving subdirectories, and put the repository root on `PYTHONPATH`. This recreates the layout assumption only; it does not recreate the historical inputs or release a new experiment. Supply reviewed local contracts, immutable source/data records and execution authorization separately.

`urban/candidate_study_queue.py` retains one historical absolute `INTERPRETER` constant. It is source-history configuration, not a portable default. Select the appropriate local interpreter before creating new frozen jobs, and keep interpreter/package compatibility checks intact. Original implementation bytes are preserved except for three rendered prose strings in `costs/collect_costs.py`: the public copy uses generic uncertainty/untimed-history wording instead of run-specific billing and recovery statements. Its parsing, arithmetic and control flow are unchanged. `SOURCE_PROVENANCE.json` records original and published code hashes. No behavioral portability refactor is implied.

## Components

| Source group | Responsibility |
| --- | --- |
| `_freeze_candidate_inventory.py`, `_run_shortlist_judges.py`, `_release_utility.py` | Bind corrected candidates, run the frozen blind reviews, and release the exact prospective fit schedule only after the required barriers. |
| `_collect_released_snapshot.py` | Read saved results and compute recipe/policy/native-prefix summaries; never generate or fit. |
| `urban/formed_jobs.py`, `qualify_generated.py`, `corrected_jobs.py`, `corrected_batch.py` | Target-free runtime qualification, statistics bindings and exact-source reuse after correction. |
| `urban/qualify_references*.py`, `reference_queue.py`, `reference_window.py`, `publish_reference_status.py` | Reference preparation and bounded scene windows, with durable page/progress receipts. The versioned qualifier is a preserved profile-specific entry point, not an automatically selected fallback. |
| `urban/canonical_feature_queue.py`, `general_feature_window.py`, `feature_lane_continuation.py`, `audit_feature_continuation.py`, `early_audit_lane1.py`, `make_*queue.py`, `finalize_formed_prep.py` | Coordinate distinct immutable feature programs across bounded preparation lanes and fill idle general capacity without duplicate publication. |
| `urban/source_preparation_claim.py` | Exclusive per-program ownership with token-checked release. A stale timestamp or invisible process is not sufficient proof to reclaim another owner's work. |
| `urban/candidate_study_queue.py`, `parallel_candidate_queue.py`, `activate_*scheduler.py`, `activate_parallel_candidates.py` | Preserve primary-pair selection, freeze winners, confirm selected sources, then complete the declared bank audit. A resource lease controls concurrency without changing the study's scientific order. |
| `urban/verify_saved_completion.py` | Verify saved source/model/row/setting identities and closed guards/claims without fitting. |
| `costs/collect_costs.py` | Deduplicate physical model receipts and account separately for API, preparation, fitting, scoring, confirmation and audit work. |
| `urban/test_*.py`, `costs/test_collect_costs.py` | Synthetic checks for phase order, exact tie rules, ownership, safe resume, observed worker exits, resource observations, qualification/reuse and cost deduplication. |

A guard interrupted before producing a model is not a saved RF checkpoint. A completed model can resume at scoring. A duplicate worker must not steal/delete another worker's claim. Resource-only scheduling changes must preserve the declared candidates, row IDs, seeds and learner settings.

## Tests after restoring the expected layout

The archive tests use local fixtures and mocks. The API/training runners are separate from these tests. With the source tree restored under the original directory depth, the root directory available on `PYTHONPATH`, and the selected task dependencies installed:

```powershell
python -m unittest discover -s temp_content/milestones/local_study/urban -p 'test_*.py' -q
python -m unittest discover -s temp_content/milestones/local_study/costs -p 'test_*.py' -q
```

Do not run `candidate_study_queue.py`, `parallel_candidate_queue.py`, activation helpers or window preparers simply to inspect the archive: those entry points can start actual workers when their local prerequisites are satisfied. Inspect source or `--help` instead.

## What is deliberately absent

Superseded source snapshots, throwaway patch/probe scripts, generated extractor modules, decoded API outputs, report writers/validators encoding observed results, and concrete runtime protocol/manifests are excluded. The maintained reusable components remain under `experiments/feature_workflow`, `experiments/semanticurban` and `tests/auto_prompting`; see the [implementation guide](../../docs/implementation/feedforward_study.md).
