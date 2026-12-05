"""Opt-in local evidence for diagnostics; never used as expert prompt input."""
from __future__ import annotations

from hashlib import sha256
import gzip
import json
from pathlib import Path
import pickle

import pandas as pd


def frame_fingerprint(frame: pd.DataFrame, *, chunk_rows: int = 65536, columns: list[str] | None = None) -> dict:
    digest = sha256()
    schema = [(str(name), str(frame[name].dtype)) for name in (frame.columns if columns is None else columns)]
    digest.update(json.dumps(schema).encode())
    for start in range(0, len(frame), chunk_rows):
        chunk = frame.iloc[start:start + chunk_rows]
        if columns is not None:
            chunk = chunk.loc[:, columns]
        digest.update(pd.util.hash_pandas_object(chunk, index=True).values.tobytes())
    return {"rows": len(frame), "columns": schema, "sha256": digest.hexdigest()}


class DiagnosticEvidence:
    """Observe existing fits without changing their datasets or stopping rule."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)

    def __call__(self, event: str, *, stage: str, **items):
        if event == "extracted":
            with gzip.open(self.directory / f"{stage}_cache.pkl.gz", "wb") as handle:
                pickle.dump(items["cache"], handle, protocol=pickle.HIGHEST_PROTOCOL)
            fingerprints = {
                name: frame_fingerprint(items[name]) for name in ("fit_features", "predict_features")
            }
            for name in ("fit_frame", "predict_frame"):
                keys = [key for key in ("building_id", "meter", "timestamp") if key in items[name]]
                fingerprints[name + "_row_keys"] = frame_fingerprint(items[name], columns=keys)
            fingerprints["fit_target_raw_kwh"] = frame_fingerprint(items["fit_frame"], columns=["meter_reading"])
            (self.directory / f"{stage}_feature_fingerprints.json").write_text(json.dumps(fingerprints, indent=2) + "\n", encoding="utf-8")
        elif event == "callbacks":
            arm = items["arm"]
            path = self.directory / f"{stage}_{arm}_learning_curve.jsonl"

            def record_iteration(environment):
                # eval_train uses the booster training scores already maintained
                # during fitting. It does not add a dataset or a stopping metric.
                values = environment.model.eval_train()
                values += list(environment.evaluation_result_list or [])
                row = {"iteration": environment.iteration + 1}
                row.update({f"{dataset}:{metric}": float(value) for dataset, metric, value, *_ in values})
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")

            record_iteration.order = 20
            record_iteration.before_iteration = False
            return [record_iteration]
        elif event == "fitted":
            arm, booster = items["arm"], items["booster"]
            stem = f"{stage}_{arm}"
            booster.save_model(str(self.directory / f"{stem}_booster.txt"), num_iteration=items["best_iteration"])
            pd.DataFrame({
                "feature": booster.feature_name(),
                "gain": booster.feature_importance(importance_type="gain", iteration=items["best_iteration"]),
                "split": booster.feature_importance(importance_type="split", iteration=items["best_iteration"]),
            }).to_csv(self.directory / f"{stem}_importance.csv", index=False)
            if stage == "outer":
                score = items["score_frame"]
                keys = [name for name in ("building_id", "meter", "timestamp") if name in score]
                predictions = score.loc[:, keys].copy()
                predictions.insert(0, "source_index", score.index)
                predictions["target_log1p"] = items["target_log1p"]
                predictions["prediction_log1p"] = items["predictions"]
                predictions.to_parquet(self.directory / f"{stem}_predictions.parquet", index=False)
                # Learner-side diagnostics only; these records never enter the
                # correction writer or the expert input contract.
                import numpy as np
                residual = items["target_log1p"] - items["predictions"]
                errors = pd.DataFrame({"squared_error": np.square(residual), "signed_error": residual}, index=score.index)
                for group in ("meter", "site_id"):
                    if group in score:
                        grouped = errors.groupby(score[group], observed=True, dropna=False).agg(
                            n=("squared_error", "size"), mse=("squared_error", "mean"), mean_log_error=("signed_error", "mean"),
                        )
                        grouped["rmsle"] = np.sqrt(grouped.pop("mse"))
                        grouped.to_csv(self.directory / f"{stem}_errors_by_{group}.csv")
                if "timestamp" in score:
                    grouped = errors.groupby(pd.to_datetime(score["timestamp"]).dt.to_period("W")).agg(
                        n=("squared_error", "size"), mse=("squared_error", "mean"), mean_log_error=("signed_error", "mean"),
                    )
                    grouped["rmsle"] = np.sqrt(grouped.pop("mse"))
                    grouped.to_csv(self.directory / f"{stem}_errors_by_week.csv")
        else:
            raise ValueError(f"Unknown diagnostic evidence event {event!r}")
