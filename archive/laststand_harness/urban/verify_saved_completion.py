"""Saved-artifact component closure only: no feature, model or API execution."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin(path):
    return {"path": str(Path(path).resolve()), "sha256": sha(path)}


def fit_identity(fit):
    return [(p["scene_id"], p["start"], p["stop"],
             p["query_ids_sha256"], p["targets_sha256"]) for p in fit["pages"]]


def score_identity(score):
    return [(p["scene_id"], p["points"], p["query_ids_sha256"],
             p["targets_sha256"]) for p in score["by_scene"]]


def main():
    plan_path = HERE / "CANDIDATE_EXECUTION_PLAN.json"
    completion_path = HERE / "candidate_execution/COMPLETION.json"
    plan, done = load(plan_path), load(completion_path)
    assert done["status"] == "completed" and not done["active_workers"]
    assert done["pending_count"] == 0
    assert done["execution_plan"]["sha256"] == sha(plan_path)
    assert len(done["completed"]) == plan["total_fits"] == 48
    reference = ROOT / "launch_runs/laststand_urban/references_v3/learner/base11/seed-155"
    base_fit, base_score = load(reference / "fit.json"), load(reference / "score.json")
    fit_ids, score_ids = fit_identity(base_fit), score_identity(base_score)
    assert len(fit_ids) == 105 and len(score_ids) == 15
    assert sum(x[2] - x[1] for x in fit_ids) == 1680000
    assert sum(x[1] for x in score_ids) == 247827
    baseline_settings = {k: v for k, v in base_fit["settings"].items()
                         if k != "random_state"}
    sources = {x["candidate_id"]: x for x in plan["candidates"]}
    seen, records = set(), []
    summaries = {key: [] for key in sources}
    for item in done["completed"]:
        key, seed = item["candidate_id"], item["seed"]
        assert (key, seed) not in seen
        seen.add((key, seed))
        src = sources[key]
        assert sha(src["plan"]["path"]) == src["plan"]["sha256"]
        frozen = load(src["plan"]["path"])
        arm = next(a for a in frozen["arms"] if a["id"] == src["arm"])
        assert sha(arm["source"]) == src["source_sha256"] == arm["source_sha256"]
        assert sha(arm["mapping"]) == src["mapping_sha256"] == arm["mapping_sha256"]
        assert frozen["manifest"]["sha256"] == "0d8054b76c0ff66966d5cbc3bddbe0ea66552206af13e17625947394dddd56a1"
        assert frozen["test_used"] is False and frozen["full_scene_context"] is True
        score_path = Path(item["score"]["path"])
        assert sha(score_path) == item["score"]["sha256"]
        score, fit = load(score_path), load(score_path.parent / "fit.json")
        for artifact in (fit, score):
            assert artifact["status"] == "completed"
            assert artifact["plan_id"] == frozen["plan_id"]
            assert artifact["arm"] == src["arm"] and artifact["seed"] == seed
            assert artifact["columns"] == arm["columns"]
        assert fit["fit_points"] == 1680000 and score["score_points"] == 247827
        assert fit_identity(fit) == fit_ids and score_identity(score) == score_ids
        assert fit["class_support"] == base_fit["class_support"]
        assert fit["feature_id"] == arm["feature_id"] == src["feature_id"]
        assert {k: v for k, v in fit["settings"].items() if k != "random_state"} == baseline_settings
        assert fit["settings"]["random_state"] == seed
        assert fit["model_serialization"]["compression"] == 3
        assert Path(fit["model"]["path"]).stat().st_size == fit["model_bytes"]
        assert score["test_used"] is False
        guards = []
        for stage in ("fit", "score"):
            gp = ROOT / "launch_runs/laststand_urban/candidate_guards" / key / f"seed-{seed}" / stage / "guard.json"
            guard = load(gp)
            assert guard["status"] == "completed" and guard["returncode"] == 0
            assert guard["breach"] is None
            guards.append(pin(gp))
        summaries[key].append({"seed": seed, "miou23": score["pooled"]["miou23"],
                               "columns": len(arm["columns"])})
        records.append({"candidate_id": key, "seed": seed, "fit": pin(score_path.parent / "fit.json"),
                        "score": pin(score_path), "guards": guards,
                        "model_size_bytes": fit["model_bytes"]})
    assert seen == {(key, seed) for key in sources for seed in (155, 156, 157, 158)}
    assert not list((HERE / "parallel_candidates/model_claims").glob("*.lock"))
    assert not (HERE / "parallel_candidates/COORDINATOR.lock").exists()
    assert not list((HERE / "PROGRAM_PREPARATION_CLAIMS").glob("*.lock"))
    result = {"status": "passed", "observed_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "Saved metadata, lineage, matched row/target identities, settings, model sizes, successful guards and closed owned claims. Models are not loaded or refitted; model SHA bytes are not rehashed here. Root separately recomputes confusion-derived metrics.",
              "verification_source": pin(__file__), "execution_plan": pin(plan_path),
              "completion": pin(completion_path), "candidate_sources": 12,
              "candidate_fit_score_pairs": 48, "successful_fit_score_guards": 96,
              "fit_scenes": 105, "fit_queries": 1680000, "validation_scenes": 15,
              "validation_queries": 247827, "active_owned_workers": 0,
              "candidate_summaries": summaries, "records": records}
    output = HERE / "COMPONENT_COMPLETION_VERIFICATION.json"
    assert not output.exists(), "Preserve any previous closure receipt before rerunning."
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "pairs": 48, "guards": 96, "receipt": str(output)}))


if __name__ == "__main__":
    main()
