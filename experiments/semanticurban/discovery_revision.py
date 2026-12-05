"""Optional, separately released revision after the frozen fresh-discovery study.

By default select the first qualified ordinary/coverage attempt by fixed trial
order, never by its score. A separately declared explicit trial can instead
supply an outcome-selected failure-recovery diagnostic, without fallback. Only
the development controller sees aggregate outcomes. Ordinary realization remains
outcome-free; C is disabled. Default execution is plan-only.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import time

from experiments.semanticurban import development_feedback as bridge
from experiments.semanticurban import discovery_study as discovery
from tests.auto_prompting import run_urban_feature_modules as urban
from tests.auto_prompting.aprompt.contracts import ContractValidationError
from tests.auto_prompting.aprompt.development_revision import RevisionController, RevisionPolicy
from tests.auto_prompting.aprompt.semantic_study_state import FeatureEvidence, ModuleFlags, plain
from tests.auto_prompting.aprompt.urban_llm import UrbanSemanticLLM, validate_plan
from tests.auto_prompting.aprompt.urban_realization import mapping_columns


SCHEMA = "semanticurban.discovery-revision.v1"
D_QUEUE_LOCK = bridge.REPO / "temp_content/milestones/semantic_afternoon_20261204/.revision_worker.lock"
CORE_HEAVY_LOCK = bridge.REPO / "launch_runs/semantic_modules/.heavy_worker.lock"
POLICY_TEXT = """
SEPARATE BOUNDED DEVELOPMENT-REVISION FOLLOW-UP:
This is an outcome-guided diagnostic continuation, not another independent fresh
discovery trial. At most two challenger opportunities and one technical repair
per opportunity are permitted; failures consume their original opportunity.
C is disabled. One intervention may add or replace at most FOUR scalar outputs,
including support indicators; it may remove any explicitly named supplementary
outputs or retire a relationship. No broad semantic redraw without a prospective
question. Preserve all unrelated computations and the admitted input contract.
The controller should connect a proposed question to the earlier tested result,
state competing explanations and what this comparison could resolve, then use
the result to justify adoption, retention, uncertainty or another question.
A weak result does not uniquely identify its cause or invalidate a whole topic.
Only the controller receives aggregate outcomes. Do not quote numerical learner
scores, gains, predictions, labels or learner internals inside concern/hypothesis/
intervention/controls forwarded to ordinary feature realization. Those fields
must state a semantic question, not disclose a numeric outcome. No raw targets,
predictions, residuals, feature importance or architecture access is permitted.
"""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def queue_deadline(config):
    discovery.deadline(config)
    require(datetime.now(timezone.utc) < discovery._utc(config["start_before_utc"]),
            "Revision worker start cutoff reached while queued")


def queue_progress(path, stage, **fields):
    """Mutable durable scheduling evidence, separate from scientific records."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(stage=stage, recorded_utc=datetime.now(timezone.utc).isoformat(), **fields)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def _try_lock(stream):
    stream.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(stream):
    stream.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@contextmanager
def revision_slot(config, progress, *, lock_path=D_QUEUE_LOCK):
    """Block on the D-only kernel mutex; never hold the core slot for a child."""
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0, 2)
        if not stream.tell():
            stream.write(b"0"); stream.flush()
        acquired, last = False, -float("inf")
        try:
            while not acquired:
                queue_deadline(config)
                acquired = _try_lock(stream)
                if not acquired:
                    if time.monotonic() - last >= 5:
                        queue_progress(progress, "waiting_for_D_slot", lock_path=str(path))
                        last = time.monotonic()
                    time.sleep(.25)
            yield
        finally:
            if acquired:
                _unlock(stream)


def wait_for_construction(config, progress):
    path = config.get("wait_for_worker_progress")
    if path is None:
        return
    last = -float("inf")
    while True:
        queue_deadline(config)
        read_error = None
        try:
            record = discovery.load(path) if Path(path).is_file() else {}
        except (OSError, json.JSONDecodeError) as error:
            record, read_error = {}, type(error).__name__
        if record.get("status") in {"completed", "stopped_or_failed", "failed", "deadline_deferred", "resource_deferred"}:
            queue_progress(progress, "C_worker_terminal", construction_progress=str(path), construction_status=record["status"])
            return
        if time.monotonic() - last >= 5:
            queue_progress(progress, "waiting_for_C_worker", construction_progress=str(path),
                           construction_status=record.get("status", record.get("kind", "not_started")),
                           transient_read_error=read_error)
            last = time.monotonic()
        time.sleep(.5)


def available_memory_bytes():
    """stdlib-only desktop memory query; the API environment lacks psutil."""
    if os.name == "nt":
        import ctypes
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile",
                    "ullAvailPageFile", "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]
        state = MemoryStatus()
        state.dwLength = ctypes.sizeof(state)
        require(bool(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state))), "Windows available-memory query failed")
        return int(state.ullAvailPhys)
    return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))


def wait_for_memory(config, progress, minimum_gib):
    last = -float("inf")
    while True:
        queue_deadline(config)
        free = available_memory_bytes()
        if free >= minimum_gib * 2**30:
            return
        if time.monotonic() - last >= 5:
            queue_progress(progress, "waiting_for_desktop_memory", available_gib=free / 2**30,
                           startup_available_gib=minimum_gib)
            last = time.monotonic()
        time.sleep(.5)


def wait_for_core_slot(config, progress, *, lock_path=CORE_HEAVY_LOCK):
    """Probe/release the actual core slot after C terminal publication."""
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0, 2)
        if not stream.tell():
            stream.write(b"0"); stream.flush()
        last = -float("inf")
        while True:
            queue_deadline(config)
            if _try_lock(stream):
                _unlock(stream)  # Child supervisor must acquire this itself.
                return
            if time.monotonic() - last >= 5:
                queue_progress(progress, "waiting_for_core_slot", lock_path=str(path))
                last = time.monotonic()
            time.sleep(.25)


class QueuedRevisionRuntime(discovery.AfternoonRuntime):
    def _supervised(self, command, folder, *, heavy, limits, job_id):
        if not heavy:
            return super()._supervised(command, folder, heavy=heavy, limits=limits, job_id=job_id)
        progress = self.directory / "execution_queue" / (job_id + ".json")
        started = time.monotonic()
        wait_for_construction(self.config, progress)
        c_wait = time.monotonic() - started
        slot_requested = time.monotonic()
        with revision_slot(self.config, progress):
            slot_wait = time.monotonic() - slot_requested
            memory_started = time.monotonic()
            wait_for_memory(self.config, progress, limits["startup_available_gib"])
            memory_wait = time.monotonic() - memory_started
            core_started = time.monotonic()
            wait_for_core_slot(self.config, progress)
            core_wait = time.monotonic() - core_started
            queue_deadline(self.config)
            waits = dict(construction_wait_seconds=c_wait, D_mutex_wait_seconds=slot_wait,
                         desktop_memory_wait_seconds=memory_wait, core_slot_wait_seconds=core_wait,
                         total_queue_seconds=time.monotonic() - started)
            queue_progress(progress, "heavy_worker_entered", job_id=job_id, scheduling_costs=waits)
            worker_started = time.monotonic()
            try:
                result = super()._supervised(command, folder, heavy=heavy, limits=limits, job_id=job_id)
            except BaseException as error:
                queue_progress(progress, "heavy_worker_failed", job_id=job_id, error_type=type(error).__name__,
                               scheduling_costs=waits, supervised_call_seconds=time.monotonic() - worker_started)
                raise
            queue_progress(progress, "heavy_worker_completed", job_id=job_id, scheduling_costs=waits,
                           supervised_call_seconds=time.monotonic() - worker_started)
            return result


def validate_revision_plan(plan, parent, maximum=4):
    """Cap introduced/replaced outputs, while allowing explicit block retirement."""
    validate_plan(plan)
    old = set(mapping_columns(parent.feature_mapping))
    new = [name for block in plan["new_feature_blocks"] for name in block["feature_names"]]
    dropped = set(plan["drop_features"])
    declared = set(plan["declared_changed_features"])
    valid = (type(maximum) is int and 1 <= maximum <= 4 and len(new) <= maximum
             and len(new) == len(set(new)) and dropped <= old
             and declared == set(new) | dropped)
    if plan["operation"] == "add":
        valid = valid and bool(new) and not dropped and not set(new) & old
    elif plan["operation"] == "remove":
        valid = valid and not new and bool(dropped)
    else:
        valid = valid and bool(new or dropped)
    if not valid:
        raise ContractValidationError({"stage": "feature_plan", "errors": [
            "Revision permits at most four new/replaced scalar outputs, explicit removals of existing supplementary names, "
            "and declared changes exactly the union of introduced/replaced and removed names. Preserve unrelated outputs."]})
    return plan


class RevisionLLM(UrbanSemanticLLM):
    def __init__(self, directory, profile, config, initial_comparison):
        super().__init__(directory, profile)
        self.config = config
        self.initial_comparison = initial_comparison
        self.private_values = set()
        self._remember_outcomes(initial_comparison)

    def _remember_outcomes(self, value):
        if isinstance(value, dict):
            if value.get("metric_name") == "pooled_miou" and type(value.get("value")) in (int, float):
                self.private_values.add(float(value["value"]))
            for child in value.values():
                self._remember_outcomes(child)
        elif isinstance(value, (tuple, list)):
            for child in value:
                self._remember_outcomes(child)

    def _feature_payload(self, payload):
        """Reject structural outcomes and conspicuous numeric feedback echoes.

        This supplements role separation; it is not a proof against arbitrary
        free-text disclosure. Actual request audits remain required.
        """
        FeatureEvidence("observation", plain(payload))
        text = json.dumps(plain(payload), ensure_ascii=True)
        if re.search(r"(?:miou|rmsle|(?:learner|validation|development)\s+score|paired\s+gain)"
                     r"\s*(?:(?:was|is|of|equals)\s*)?[:=]?\s*[-+]?(?:\d+(?:\.\d*)?|\.\d+)",
                     text, flags=re.IGNORECASE):
            raise ValueError("Numeric performance context cannot enter ordinary realization")
        tokens = set(re.findall(r"(?<![\w.])[-+]?(?:\d+\.\d+|\.\d+)(?![\w.])", text))
        for value in self.private_values:
            if not math.isfinite(value) or value in (0, 1):
                continue
            variants = {str(value), *(format(value, "." + str(n) + "f") for n in (4, 5, 6))}
            variants |= {str(value * 100), *(format(value * 100, "." + str(n) + "f") for n in (4, 5, 6))}
            if tokens & variants:
                raise ValueError("A remembered numeric outcome cannot enter ordinary realization")
        return payload

    def ask(self, name, instruction, payload, **kwargs):
        discovery.deadline(self.config, api=True)
        # This extra paired result is delivered only to the controller proposer.
        # Plan/code requests have no development_feedback field and receive none.
        controller = name.startswith("opportunity-") or name.startswith("assessment-")
        if controller:
            self._remember_outcomes(payload)
        else:
            self._feature_payload(payload)
        if name.startswith("opportunity-"):
            payload = {**payload, "initial_discovery_comparison": plain(self.initial_comparison)}
        return super().ask(name, instruction + POLICY_TEXT, payload, **kwargs)

    def realization_plan(self, name, request, **kwargs):
        plan = super().realization_plan(name, request, **kwargs)
        return validate_revision_plan(plan, request.incumbent,
                                      self.config["maximum_new_or_replaced_outputs"])


def select_first_qualified(config):
    """Select from formation status only; disclose any outcome-selected target."""
    require(config.get("schema") == SCHEMA, "Wrong discovery-revision schema")
    policy = config.get("primary_policy")
    require(policy in {"ordinary", "coverage"}, "Unknown primary policy")
    expected = [("o" if policy == "ordinary" else "c") + str(i) for i in (1, 2, 3)]
    selected_trial = config.get("selected_trial")
    require(selected_trial is None or selected_trial in expected,
            "Explicit diagnostic trial must belong to the exact declared primary policy")
    paths = config.get("primary_configs")
    require(isinstance(paths, list) and len(paths) == 3,
            "Exactly three fixed-order primary configurations are required")
    records = []
    for expected_id, path in zip(expected, paths):
        primary = discovery.load(path)
        require(primary["trial_id"] == expected_id and primary["policy"] == policy,
                "Primary line differs from its fixed trial order")
        record, candidate = discovery._completed(primary)
        records.append(dict(trial_id=expected_id, status=record["status"],
                            primary_config=bridge.pin(path), formation=record))
        if record["status"] == "qualified" and (selected_trial is None or expected_id == selected_trial):
            return primary, record, candidate, records
        if expected_id == selected_trial:
            # An explicit target cannot be replaced with an earlier/later winner.
            return None, None, None, records
    return None, None, None, records


def selection_description(config):
    if config.get("selected_trial") is None:
        return dict(selection_rule="first qualified in fixed order; never score-ranked",
                    selection_is_outcome_selected=False, requested_trial=None)
    return dict(selection_rule="explicit outcome-selected diagnostic trial; no fallback; not an unbiased policy estimate",
                selection_is_outcome_selected=True, requested_trial=config["selected_trial"],
                selection_rationale=config.get("selection_rationale",
                    "Targeted after inspecting this trial's primary outcome to study failure recovery"))


def validate_primary_completion(collection):
    """Check saved successful metrics/progress; retain explicit failed attempts."""
    for row in collection["primary_rows"]:
        if row.get("usefulness") == "technical_or_contract_failure":
            require(row.get("score") is None and row.get("formation_status") in {"nomination_failed", "realization_failed", "unqualified"},
                    "Failed primary opportunity is mislabeled as a successful score")
            continue
        score = row.get("score")
        require(isinstance(score, dict) and row.get("formation_status") in {"qualified", "retain", "unresolved"}
                and score.get("candidate_id") == row.get("selected_id"), "Primary metric is missing or identifies another selection")
        saved = discovery.load(bridge.checked(score["learner_result"]))
        evidence = saved.get("evidence", {})
        require(evidence.get("status") == "complete" and evidence.get("candidate_id") == score["candidate_id"]
                and evidence.get("evaluation_id") == score.get("evaluation_id") and evidence.get("metric_name") == "pooled_miou"
                and evidence.get("direction") == "maximize" and evidence.get("value") == score.get("value")
                and type(score.get("value")) in (int, float) and math.isfinite(score["value"]) and 0 <= score["value"] <= 1,
                "Primary saved metric/evaluation differs from its pinned collection")
        progress = discovery.load(bridge.checked(score["supervisor_progress"]))
        require(progress.get("status") == "completed" and progress.get("returncode") == 0 and progress.get("guard") is None,
                "Primary evaluation did not complete successfully")


def resolve(config):
    require(config.get("maximum_new_or_replaced_outputs") == 4,
            "The prospective follow-up allowance is four new/replaced outputs")
    require(config.get("max_challenger_opportunities") == 2,
            "The prospective follow-up allowance is two challenger opportunities")
    allow_pending = config.get("allow_pending_construction_evaluation", False)
    require(type(allow_pending) is bool, "Pending-construction execution amendment must be an explicit boolean")
    collection = discovery.load(bridge.checked(config["primary_collection"]))
    require(collection.get("schema") == "semanticurban.fresh-discovery-collection.v1"
            and collection.get("primary_complete") is True
            and ((collection.get("status") == "complete" and collection.get("construction_evaluation_complete") is True)
                 or (allow_pending and collection.get("status") in {"complete", "partial"}
                     and type(collection.get("construction_evaluation_complete")) is bool)),
            "Revision requires the completed primary collection and its declared construction barrier")
    require({row.get("trial_id") for row in collection.get("primary_rows", [])}
            == {"o1", "o2", "o3", "c1", "c2", "c3"}
            and len(collection["primary_rows"]) == 6,
            "Revision collection does not contain the exact six primary attempts")
    require(collection.get("cohort_seal") == bridge.pin(config["cohort_seal"]),
            "Revision collection and primary formation seal differ")
    validate_primary_completion(collection)
    primary, record, candidate, attempts = select_first_qualified(config)
    output = Path(config["output_dir"]).resolve()
    require(output.is_relative_to(bridge.REPO), "Revision outputs must stay in the improvement mirror")
    if primary is None:
        return dict(eligible=False, **selection_description(config),
                    attempts=attempts, output_dir=str(output)), None, None
    discovery.verify_config(primary)
    discovery.verify_cohort_seal(primary, config["cohort_seal"])
    wait_progress = config.get("wait_for_worker_progress")
    if allow_pending:
        require(isinstance(wait_progress, str) and bool(wait_progress), "Pipelined D requires its explicit C worker progress path")
        seal = discovery.load(config["cohort_seal"])
        auxiliary = [row for row in seal["auxiliary_formations"] if row["trial_id"] == "matched-C"]
        require(len(auxiliary) == 1, "Pipelined D needs one sealed terminal C formation")
        construction = discovery.load(bridge.checked(auxiliary[0]["receipt"]))
        require(construction.get("schema") == "semanticurban.matched-discovery-construction.v1.result"
                and isinstance(construction.get("selected_id"), str) and len(construction["selected_id"]) == 64,
                "Pipelined D requires the sealed C selected artifact")
        expected_progress = Path(primary["shared_dir"]) / "eval" / construction["selected_id"][:16] / "progress.json"
        require(Path(wait_progress).resolve() == expected_progress.resolve(), "D wait path does not identify the exact sealed C worker")
    else:
        require(wait_progress is None, "An explicit C worker wait requires the declared pipelining amendment")
    require(not output.is_relative_to(Path(primary["shared_dir"]).resolve())
            and all(output != Path(discovery.load(p)["output_dir"]).resolve()
                    for p in config["primary_configs"]), "Revision needs a separate output namespace")
    runtime_config = {**primary, "output_dir": str(output),
                      "root_candidate": record["selected_candidate"]["path"],
                      "construction": False, "development_revision": True,
                      "maximum_new_or_replaced_outputs": 4,
                      "allow_pending_construction_evaluation": allow_pending,
                      "wait_for_worker_progress": wait_progress}
    manifest = dict(eligible=True, schema=SCHEMA, primary_policy=config["primary_policy"],
                    selected_primary_trial=primary["trial_id"], initial_candidate_id=candidate.candidate_id,
                    **selection_description(config),
                    skipped_attempts=attempts[:-1], config=plain(config),
                    selected_primary_config=bridge.pin(next(p for p in config["primary_configs"]
                        if discovery.load(p)["trial_id"] == primary["trial_id"])),
                    selected_primary_formation=record, cohort_seal=bridge.pin(config["cohort_seal"]),
                    primary_collection=config["primary_collection"],
                    execution_amendment=dict(version="pipelined_D_v1", allow_pending_construction_evaluation=allow_pending,
                        primary_all_six_complete=True, C_formation_sealed=True, wait_for_worker_progress=wait_progress,
                        heavy_queue="D-only blocking kernel mutex; then probe/release unchanged core heavy slot",
                        primary_collection_status=collection["status"]),
                    implementation=bridge.pin(__file__), construction_enabled=False,
                    max_challenger_opportunities=2, max_technical_repairs=1,
                    maximum_new_or_replaced_outputs=4, removal_allowance="explicit existing supplementary names",
                    statistical_review_policy="qualification-only; unchanged from the primary study",
                    outcome_feedback="aggregate results to controller only; no raw labels/predictions/internals")
    return manifest, runtime_config, candidate


def execute(config):
    manifest, runtime_config, initial = resolve(config)
    require(manifest["eligible"], "No qualified primary attempt; this line cannot silently start from another recipient")
    require(os.environ.get("APROMPT_BUDGET_FILE"), "Revision needs a durable API ledger")
    discovery.deadline(runtime_config, api=True)
    runtime = QueuedRevisionRuntime(runtime_config)
    initial_outcome = runtime.recover(initial)
    require(initial_outcome is not None, "Primary evaluation must already be complete; no hidden initial fit")
    primary = discovery.load(manifest["selected_primary_config"]["path"])
    reference = runtime.candidate(discovery.CandidateArtifact.load(primary["root_candidate"]).candidate_id)
    reference_outcome = runtime.recover(reference)
    require(reference_outcome is not None, "Paired rich-recipient reference must already be complete")
    comparison = dict(reference=reference_outcome.controller_view(),
                      fresh_initial=initial_outcome.controller_view(),
                      interpretation_limit="One complete-representation comparison does not identify a unique cause")
    runtime.llm = RevisionLLM(runtime.directory / "api", runtime_config["profile"],
                              runtime_config, comparison)
    urban.save_exact(runtime.directory / "followup_manifest.json", manifest)
    evidence = urban.frozen_initial_evidence(runtime, initial, "initial_feature_evidence")
    controller = RevisionController(runtime.directory / "revision",
        flags=ModuleFlags(construction=False, development_revision=True),
        policy=RevisionPolicy(max_opportunities=2, max_probes_per_opportunity=0,
                              max_technical_repairs=1, metric_name="pooled_miou", direction="maximize"),
        proposer=lambda request: runtime.llm.propose("opportunity-" + str(request.opportunity),
                                                    request, construction_enabled=False),
        generator=runtime.build, qualifier=runtime.qualify, evaluator=runtime.evaluate,
        repair=lambda request: runtime.build(request.generation, repair=request),
        assessor=lambda request: runtime.llm.assess("assessment-" + request.challenger.candidate_id[:12], request),
        evaluation_recovery=runtime.recover, feature_evidence_provider=runtime.feature_evidence,
        protocol_manifest={"followup": manifest, "initial_discovery_comparison": comparison})
    result = controller.run(initial, initial_evidence=initial_outcome, feature_evidence=evidence)
    runtime.register(result.selected)
    result.selected.save(runtime.directory / "selected_candidate.json")
    output = dict(schema=SCHEMA + ".result", **result.to_dict(), primary_policy=config["primary_policy"],
                  selected_primary_trial=manifest["selected_primary_trial"],
                  adaptive_outcome_guided=True, primary_study_unchanged=True)
    urban.save_exact(runtime.directory / "result.json", output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    config = discovery.load(args.config)
    result = execute(config) if args.run else dict(mode="plan", new_api_or_training=False,
                                                 **resolve(config)[0])
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
