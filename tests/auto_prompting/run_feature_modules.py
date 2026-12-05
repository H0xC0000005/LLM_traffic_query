"""Run explicit independent feature-module recipes; default is plan only.

API work uses the LLM environment. Learner and computation work use separate
declared interpreters and saved, guarded subprocess jobs. No module-2 import is
performed when construction is disabled.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tests.auto_prompting.aprompt.semantic_study_state import (
    CandidateArtifact, EvaluationEvidence, FeatureEvidence, ModuleFlags, QualificationEvidence, plain,
)
from tests.auto_prompting.aprompt.semantic_llm import SemanticLLM, write_json
from tests.auto_prompting.aprompt.candidate_realization import (
    RealizationSpec, mapping_columns, materialize_candidate, realize_candidate,
)
from tests.auto_prompting.aprompt.contracts import ContractValidationError, validate_plan_contract, validate_code_contract
from experiments.ashrae import development_feedback as bridge


def load(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml
        return yaml.safe_load(text)
    return json.loads(text)


def run_small(command, *, timeout=300, log=None):
    result = subprocess.run([str(item) for item in command], cwd=ROOT, capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=timeout,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if log:
        write_json(log, {"command": [str(item) for item in command], "returncode": result.returncode,
                         "stdout": result.stdout, "stderr": result.stderr})
    return result


def merge_mapping(parent, plan):
    """Keep untouched metadata and deterministically reindex the final collection."""
    new_blocks = plan.get("new_feature_blocks") or []
    new_names = [name for block in new_blocks for name in block["feature_names"]]
    removed = set(plan.get("drop_features") or []) | set(new_names)
    result = []
    for old in plain(parent.feature_mapping)["blocks"]:
        names = list(old["feature_names"])
        dimensions = {row.get("name", names[row["index"] - old["feature_indices"]["start"]]): row
                      for row in old.get("dimensions", [])}
        kept = [name for name in names if name not in removed]
        if kept:
            block = dict(old)
            block["feature_names"] = kept
            block["dimensions"] = [dict(dimensions[name]) for name in kept]
            result.append(block)
    result.extend(plain(new_blocks))
    index = 0
    for block in result:
        names = block["feature_names"]
        dims = {row["name"]: row for row in block["dimensions"]}
        block["dimensions"] = [{**dims[name], "index": index + offset, "name": name}
                               for offset, name in enumerate(names)]
        block["feature_indices"] = {"start": index, "end": index + len(names)}
        index += len(names)
    mapping_columns(result)
    return result


def validate_delta_source(source):
    tree = ast.parse(source)
    allowed = {"numpy", "pandas", "math", "datetime", "calendar", "collections", "typing", "scipy"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if any(name.split(".")[0] not in allowed for name in names):
                raise ValueError("Generated delta imports an undeclared non-numerical module")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in {"open", "eval", "exec", "__import__"}:
                raise ValueError("Generated delta requests external execution or file access")
            if isinstance(node.func, ast.Attribute) and (node.func.attr.startswith("read_")
                    or node.func.attr in {"load", "loadtxt", "save", "savetxt", "to_csv", "to_parquet"}):
                raise ValueError("Generated delta requests external data access")
    if not any(isinstance(node, ast.FunctionDef) and node.name == "apply_feature_change" for node in tree.body):
        raise ValueError("Generated delta lacks its declared entry point")


class ModuleRuntime:
    def __init__(self, config):
        self.config = config
        self.directory = Path(config["output_dir"]).resolve()
        self.shared = Path(config["shared_dir"]).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.shared.mkdir(parents=True, exist_ok=True)
        self.llm = SemanticLLM(self.directory / "api", config["profile"])
        self.jobs = {}
        self.qualifications = {}
        self.materialized = {}

    def snapshot(self, candidate):
        return materialize_candidate(candidate)

    def job(self, candidate):
        if candidate.candidate_id in self.jobs:
            return self.jobs[candidate.candidate_id]
        snapshot = self.snapshot(candidate)
        directory = self.shared / "eval" / candidate.candidate_id[:16]
        document = directory.with_suffix(".job.json")
        job = bridge.build_job(candidate_id=candidate.candidate_id, extractor=snapshot.extractor,
                               mapping=snapshot.mapping, context_bindings=snapshot.context_bindings,
                               context_artifact=Path(self.config["context_artifact"]),
                               data_parquet=Path(self.config["data_parquet"]), output_dir=directory / "result",
                               interpreter=Path(self.config["python_energy"]),
                               dependency_files=snapshot.dependency_files,
                               export_feature_statistics=True)
        if document.exists():
            if load(document) != job:
                raise ValueError("Resolved evaluation differs from the frozen candidate job")
        else:
            write_json(document, job)
        self.jobs[candidate.candidate_id] = job
        return job

    def qualify(self, candidate, proposal=None):
        job = self.job(candidate)
        folder = self.shared / "qual" / candidate.candidate_id[:16]
        receipt = folder / "qualification_receipt.json"
        if not receipt.exists():
            command = [self.config["python_energy"], "-u", str(ROOT / "experiments/ashrae/qualify_semantic_candidate.py"),
                       "--job", str(Path(job["output_dir"]).parent.with_suffix(".job.json")),
                       "--fixture", self.config["fixture"], "--output-dir", str(folder),
                       "--max-rows", "8192", "--export-distributions"]
            result = run_small(command, timeout=300, log=folder.with_suffix(".process.json"))
            if result.returncode and not receipt.exists():
                raise RuntimeError("Bounded qualification failed before its receipt")
        result = load(receipt)
        valid = result["status"] == "qualified"
        self.qualifications[candidate.candidate_id] = result
        checks = ("bounded_fixture_pass", "state_and_context_boundaries", "mapping_and_unchanged_columns") if valid else ()
        return QualificationEvidence(candidate_id=candidate.candidate_id, valid=valid,
                                     contrast_supported=valid, checks=checks,
                                     issues=() if valid else (result.get("error_type", "qualification_failed"),),
                                     technical_failure=not valid)

    def feature_evidence(self, candidate):
        self.qualify(candidate)
        payload = load(self.shared / "qual" / candidate.candidate_id[:16] / "construction_evidence.json")
        scope = "bounded qualification fixture, not full-cohort support"
        distributions = payload.get("distributions", [])
        snapshot = self.snapshot(candidate)
        possible = [Path(self.job(candidate)["output_dir"])]
        if self.config.get("root_statistics"):
            possible.append(Path(self.config["root_statistics"]))
        for directory in possible:
            manifest_path = directory / "feature_stats_manifest.json"
            if not manifest_path.exists():
                continue
            manifest = load(manifest_path)
            mapping_path = Path(manifest["mapping"]["path"])
            if (manifest["extractor"]["sha256"] == snapshot.extractor_sha256
                    and manifest["n_samples"] == 2494235
                    and load(mapping_path) == load(snapshot.mapping)):
                distributions = bridge.distribution_evidence(directory)["distributions"]
                scope = "full fixed development feature observations, 2494235 rows; no outcome-selected observations"
                break
        provenance = {"candidate_id":candidate.candidate_id,"scope":scope}
        return (FeatureEvidence(kind="computation_checks", summary={"computation": payload["computation"]},
                                provenance={"candidate_id":candidate.candidate_id}),
                FeatureEvidence(kind="feature_statistics", summary={"distributions": distributions},
                                provenance=provenance))

    def recover(self, candidate):
        job = self.job(candidate)
        settings = Path(job["output_dir"]) / "evaluation_settings.json"
        if not settings.exists() or load(settings).get("status") != "complete":
            return None
        payload = bridge.ingest_result(job)
        return self.outcome(payload)

    @staticmethod
    def outcome(payload):
        fields = ("candidate_id", "evaluation_id", "protocol_id", "split", "arm", "rmsle", "n_fit", "n_dev", "status", "costs")
        data = {key: payload[key] for key in fields}
        # Task-private execution metadata is kept in saved results; the generic
        # controller receives only scalar, quantified cost observations.
        data["costs"] = {key:value for key,value in data["costs"].items()
                         if type(value) in (int,float) and value >= 0}
        return EvaluationEvidence(**data)

    def evaluate(self, candidate):
        old = self.recover(candidate)
        if old:
            return old
        qualification = self.qualify(candidate)
        if not qualification.valid:
            raise ValueError("A full learner evaluation requires bounded qualification")
        job = self.job(candidate)
        parent = Path(job["output_dir"]).parent
        spec_path = parent.with_suffix(".supervisor.json")
        spec = {"job_id": "semantic-" + candidate.candidate_id[:16], "argv": job["run_command"],
                "cwd": str(ROOT), "output_root": str(parent), "due_utc": self.config["due_utc"],
                "start_before_utc": self.config["start_before_utc"], "heavy": True,
                "native_num_threads_zero": True,
                "limits": {"startup_available_gib":36,"max_tree_rss_gib":28,"min_available_gib":8,
                           "wall_seconds":5400,"poll_seconds":0.1,"progress_seconds":5}}
        if spec_path.exists():
            if load(spec_path) != spec:
                raise ValueError("Supervisor job changed")
        else:
            write_json(spec_path, spec)
        if (parent / "supervisor.started.json").exists():
            raise RuntimeError("A previous unfinished learner attempt is preserved; no automatic restart")
        result = run_small([self.config["python_supervisor"], "-m", "experiments.feature_workflow.supervise",
                            "--job-spec", str(spec_path), "--run"], timeout=5460,
                           log=parent.with_suffix(".supervisor_process.json"))
        if result.returncode:
            raise RuntimeError("Guarded learner job did not complete; partial outputs preserved")
        evidence = self.recover(candidate)
        if evidence is None:
            raise RuntimeError("Learner exited without a verified complete matched result")
        write_json(parent / "admitted_outcome.json", evidence.to_dict())
        return evidence

    def build(self, request, *, repair=None, construction_result=None):
        suffix = request.proposal.proposal_id[:12] + "-" + request.incumbent.candidate_id[:8]
        if repair is not None:
            suffix += "-repair"
        name = "candidate-" + suffix
        destination = self.directory / "cand" / suffix
        existing = destination / "candidate.json"
        if existing.exists():
            return CandidateArtifact.load(existing)
        if repair is None:
            plan = self.llm.realization_plan(name + "-plan", request, construction_result=construction_result)
        elif repair.candidate is not None:
            plan = plain(repair.candidate.provenance)["realization_plan"]
        else:
            plan = self.llm.realization_plan(name + "-plan", request,
                                             technical_issues=repair.issues,
                                             construction_result=construction_result)
        information = self.llm.facts["information_contract"]
        checked = validate_plan_contract({"feature_plan": plan["feature_plan"]}, information)
        if not checked["ok"]:
            raise ContractValidationError(checked)
        mapping = merge_mapping(request.incumbent, plan)
        payload = {"incumbent": request.incumbent.construction_view(), "selected_plan": plan,
                   "final_feature_names": list(mapping_columns(mapping))}
        if repair is not None:
            payload["technical_repair"] = repair.to_dict()
        code = self.llm.synthesize_delta(name + "-code", payload)
        validate_delta_source(code["change_code"])
        checked_code = validate_code_contract(code, {"feature_plan": plan["feature_plan"]}, information)
        if not checked_code["ok"]:
            raise ContractValidationError(checked_code)
        common = load(ROOT / "experiments/ashrae/shared_context_bindings.json")["bindings"]
        bindings = [item for item in common if item["name"] in (plan.get("required_context") or [])]
        requested = set(plan.get("required_context") or [])
        if requested != {item["name"] for item in bindings}:
            raise ValueError("Targeted plan requested unknown caller context")
        spec = RealizationSpec(operation=plan["operation"], change_code=code["change_code"],
                               output_mapping=mapping,
                               declared_changed_features=tuple(plan["declared_changed_features"]),
                               drop_features=tuple(plan.get("drop_features") or []),
                               topics=tuple(plan["topics"]),
                               plans={"parent": plain(request.incumbent.plans), "targeted_plan": plan["feature_plan"]},
                               context_bindings=tuple(bindings),
                               new_topic_metadata={"summary":plan["summary"],"prospective_request":request.proposal.generation_view()})
        candidate = realize_candidate(request.incumbent, spec, artifact_dir=destination,
                                      provenance={"realization_plan":plan,"code_contract":checked_code,
                                                  "role":"ordinary_targeted_realization",
                                                  "request_id":name,"technical_repair":repair is not None,
                                                  **({"construction":plain(construction_result)}
                                                     if construction_result is not None else {})})
        materialize_candidate(candidate)
        return candidate

    def probe(self, request):
        # Existing aggregates are admitted observations, not a new cohort query.
        raise ValueError("No new observation probe adapter selected; use admitted feature evidence")


def execute(config):
    flags = ModuleFlags(construction=config["construction"], development_revision=config["development_revision"])
    runtime = ModuleRuntime(config)
    initial = CandidateArtifact.load(config["root_candidate"])
    evidence = runtime.feature_evidence(initial)
    construction = None
    if flags.construction:
        # Explicit optional import: the 3-only path cannot invoke this mechanism.
        from tests.auto_prompting.aprompt.semantic_construction import construct_candidate, finalized_construction_receipt
        construction = construct_candidate
        if config.get("construction_initial"):
            initial = CandidateArtifact.load(config["construction_initial"])
        else:
            initial = construction(runtime, initial, evidence, name="initial-construction")
        evidence = runtime.feature_evidence(initial)
    if flags.development_revision:
        from tests.auto_prompting.aprompt.development_revision import RevisionController
        def generator(request):
            if construction is not None:
                episode_name = "challenger-" + request.proposal.proposal_id[:12]
                candidate = construction(runtime, request.incumbent, request.feature_evidence,
                                         name=episode_name, proposal=request.proposal)
                receipt = finalized_construction_receipt(runtime, episode_name)
                if receipt["classification"] != "constructed":
                    raise RuntimeError("Construction did not realize the requested challenger ("
                                       + receipt["disposition"] + "); no new representation was evaluated.")
                return candidate
            return runtime.build(request)
        controller = RevisionController(
            runtime.directory / "revision", flags=flags,
            proposer=lambda request: runtime.llm.propose("opportunity-" + str(request.opportunity), request,
                                                        construction_enabled=flags.construction),
            generator=generator, qualifier=runtime.qualify, evaluator=runtime.evaluate,
            # Construction owns its one technical repair. An outer ordinary
            # repair could bypass its selected meaning or double that budget.
            repair=None if construction is not None else lambda request: runtime.build(request.generation, repair=request),
            assessor=lambda request: runtime.llm.assess("assessment-" + request.challenger.candidate_id[:12], request),
            evaluation_recovery=runtime.recover,
            feature_evidence_provider=runtime.feature_evidence,
            protocol_manifest={"config":config,"profile_sha256":sha256(Path(config["profile"]).read_bytes()).hexdigest()})
        result = controller.run(initial, initial_evidence=runtime.recover(initial), feature_evidence=evidence)
        selected = result.selected
        output = result.to_dict()
    else:
        selected = initial
        output = {"selected_id":selected.candidate_id, "outcome":runtime.evaluate(selected).controller_view(),
                  "recipe":"construction_only" if flags.construction else "ordinary_control"}
    selected.save(runtime.directory / "selected_candidate.json")
    result_path = runtime.directory / "result.json"
    if result_path.exists():
        if load(result_path) != output:
            raise ValueError("Completed recipe result differs from the immutable saved result")
    else:
        write_json(result_path, output)
    print(json.dumps(output, indent=2, allow_nan=False))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    config = load(args.config)
    flags = ModuleFlags(construction=config["construction"], development_revision=config["development_revision"])
    if not args.run:
        print(json.dumps({"mode":"plan","flags":flags.to_dict(),"root_candidate":config["root_candidate"],
                          "output_dir":config["output_dir"],"max_challenger_opportunities":2 if flags.development_revision else 0,
                          "new_api_or_training":False}, indent=2))
        return 0
    if not os.environ.get("APROMPT_BUDGET_FILE"):
        raise ValueError("Live module study requires the shared API budget ledger")
    if datetime.now(timezone.utc) >= datetime.fromisoformat(config["due_utc"]):
        raise ValueError("Overnight execution deadline reached")
    execute(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
