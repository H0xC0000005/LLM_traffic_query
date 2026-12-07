# Historical ASHRAE recovery worker

[`resume_legacy_ashrae_fold4.py`](resume_legacy_ashrae_fold4.py) preserves the narrowly qualified recovery path for the legacy four-fold LightGBM runner. It reuses the completed folds and fourth-fold inner early-stopping state from a compatible interrupted run, then performs only the unfinished fourth-fold outer feature preparation/refit/scoring. It is not a general checkpoint-resume interface.

The source checks the original runner/extractor hashes, exact software environment, scientific arguments, prepared-data inventory, preflight record, completed feature manifests, inner curves and expected failure signature before recovery. Inputs must be the separately retained original job and partial-model directories. Results are written under a new short `launch_runs/` output root; the old attempt is preserved.

The [launcher recipe](../../../launchers/configs/ashrae_legacy_replication_resume.yaml) names this source worker while leaving its data, preflight, logs, curves, model state and generated extractor as local runtime inputs. Those artifacts are intentionally absent from Git. Publishing the worker does not publish their contents, establish a new result or make a fresh clone self-contained for historical replay.

Inspect its interface from the repository root:

```powershell
python experiments/ashrae/archive/resume_legacy_ashrae_fold4.py --help
```

Execution requires explicit `--run` and compatible `--failed-job`, `--partial-model-dir` and `--output-root` arguments. The same source bytes were formerly stored under a local milestone directory. The new location preserves the original depth used to resolve the repository root; no scientific behavior is changed.
