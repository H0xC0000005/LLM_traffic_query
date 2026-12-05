"""One input-only information-role review, ordinary realization, no auto-fit."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from experiments.semanticurban import development_feedback as bridge
from experiments.semanticurban.construction_adapter import UrbanConstructionAdapter
from experiments.semanticurban.verify_semantic_result import BASE_COLUMNS
from tests.auto_prompting import run_urban_feature_modules as urban
from tests.auto_prompting.aprompt.contracts import ContractValidationError
from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact, FeatureEvidence, StageStore, content_hash, plain
from tests.auto_prompting.aprompt.urban_llm import UrbanSemanticLLM, validate_plan, urban_facts
from tests.auto_prompting.aprompt.urban_realization import mapping_columns

SCHEMA="semanticurban.input-coverage.v1"
ROOT_ID="5f68d4dc174e35ae61b8405f4fa13d1488109445ad48d7bab4d0dca8138b7dc4"
INPUTS={"points","colors","intensity","query_indices"}
FIELDS={"action","information_roles","counterexample","relation","reason"}
ROLE_FIELDS={"features","distinguishes","reference","support","limits"}
PAIR_FIELDS={"condition_a","condition_b","held_fixed","collection_check","limits"}
CHECK_FIELDS={"features","sensitivity","reason"}
RELATION_FIELDS={"name","meaning","surplus_role","requirements","realization_request","controls","computation_cost","remaining_uncertainty"}
REQUIRED_SOURCES=("experiments/semanticurban/input_coverage.py","tests/auto_prompting/run_urban_feature_modules.py",
    "tests/auto_prompting/aprompt/urban_llm.py","tests/auto_prompting/aprompt/urban_realization.py",
    "tests/auto_prompting/aprompt/semantic_study_state.py","experiments/semanticurban/development_feedback.py",
    "experiments/semanticurban/qualify_semantic_candidate.py","experiments/semanticurban/construction_adapter.py")

INSTRUCTION="""Review the operational information coverage of this complete recipient, without learner outcomes.
Use ONLY the supplied task/base meanings, Original16 source/mapping, admitted scene
observation/state contracts and frozen target-free feature evidence. No learner
score, previous choice, later successful program, private diagnosis or scene identity
is supplied. Do not infer a missing relation from any presumed learner result.
First map what the actual computations distinguish, their reference and support.
Topic labels and topic count do not establish information coverage. Account for ALL
baseline and supplementary outputs; another existing block may already respond.
Describe ONE plausible pair of task-relevant permissible conditions that could
differ while the measured representation stays insensitive or weakly informative.
State what is held fixed, which existing groups might respond, and uncertainty.
This is a hypothesis, not evidence that such pairs occur, an information-theoretic
nonredundancy proof, physical truth or demonstrated usefulness. Available raw inputs
may contain information the engineered outputs do not expose explicitly.
Nominate at most ONE compact feasible supplementary relationship, or retain/unresolved.
No favored formula, scale, lag, reference or feature library is prescribed. Do not
replace the task question with numerical cosmetics or another broad collection draw.
Keep all sixteen parent outputs/algorithms and baseline outputs unchanged. The
ordinary builder, not this review, supplies detailed executable planning and code.
Use only points/colors/intensity and query positions for alignment; state is derived
only from one full observed scene. No unavailable inputs, external files, identities,
target-derived state, outcome query or observation probe is available. Distinguish
derivable/uncomputed quantities from genuinely unavailable inputs. Unknown utility
does not forbid a defensible provisional artifact, and no change is mandatory.
Return YAML with EXACT fields (lists use [], never null; only relation/counterexample
may be null for retain/unresolved):
action: propose | retain | unresolved
information_roles: [{features: [<exact supplied recipient output names>], distinguishes: <operational distinction>, reference: <reference>, support: <observations/state/support>, limits: <what it does not establish>}]
counterexample: {condition_a: <permissible condition>, condition_b: <different condition>, held_fixed: [<controls including fitted state where relevant>], collection_check: [{features: [<exact names>], sensitivity: insensitive | weakly_informative | may_respond | unknown, reason: <check of these actual computations>}], limits: <hypothetical and utility limits>}
relation: {name: <one relation>, meaning: <measurement meaning>, surplus_role: <plausible contribution relative to ALL existing groups>, requirements: [{source_fields: [<points/colors/intensity/query_indices>], availability: provided_scene | derivable_scene | unavailable, support: <requirements>, fallback: <honest finite handling>}], realization_request: <one supplementary relation for ordinary planning; no replacement>, controls: [<preserve complete parent and scientific recipient>], computation_cost: <bounded full-scene strategy and uncertainty>, remaining_uncertainty: [<unresolved interpretation/utility>]}
reason: <why one proposal, retention or unresolved action is justified>
For retain/unresolved relation must be null. No further review draw is allowed.
"""


class CoverageError(ValueError):
    pass


def require(condition,message):
    if not condition:raise CoverageError(message)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def text(value):return isinstance(value,str) and bool(value.strip())
def strings(value,nonempty=False):return isinstance(value,list) and (not nonempty or bool(value)) and all(text(v) for v in value)


def _groups(rows,fields,names):
    require(isinstance(rows,list) and bool(rows),"A complete recipient inventory is required")
    covered=set()
    for row in rows:
        require(isinstance(row,dict) and set(row)==fields,"Information-role/check fields differ from the declared schema")
        require(strings(row["features"],True) and len(row["features"])==len(set(row["features"]))
            and set(row["features"]).issubset(names),"Inventory/check refers to unknown or repeated output names")
        require(all(text(row[k]) for k in fields-{"features"}),"Each inventory/check field needs an explicit operational account")
        covered.update(row["features"])
    require(covered==names,"Every actual baseline and parent output must be checked")


def validate_review(value,names):
    require(isinstance(value,dict) and set(value)==FIELDS,"Review fields differ from the declared schema")
    FeatureEvidence("observation",plain(value))
    require(value["action"] in {"propose","retain","unresolved"} and text(value["reason"]),"Review needs one explicit action and reason")
    _groups(value["information_roles"],ROLE_FIELDS,set(names))
    pair=value["counterexample"]
    if pair is not None:
        require(isinstance(pair,dict) and set(pair)==PAIR_FIELDS,"Counterexample fields differ from the declared schema")
        require(all(text(pair[k]) for k in ("condition_a","condition_b","limits")) and strings(pair["held_fixed"],True),"Counterexample needs conditions, controls and limits")
        _groups(pair["collection_check"],CHECK_FIELDS,set(names))
        require(all(row["sensitivity"] in {"insensitive","weakly_informative","may_respond","unknown"} for row in pair["collection_check"]),"Unknown sensitivity category")
    if value["action"]!="propose":
        require(value["relation"] is None,"No-change action cannot carry a latent generation request")
        return value
    require(pair is not None,"A proposal requires its prospective whole-collection counterexample")
    relation=value["relation"]
    require(isinstance(relation,dict) and set(relation)==RELATION_FIELDS,"Exactly one relation object is required")
    require(all(text(relation[k]) for k in RELATION_FIELDS-{"requirements","controls","remaining_uncertainty"})
        and strings(relation["controls"],True) and strings(relation["remaining_uncertainty"],True),"Relation scope, cost and uncertainty must be explicit")
    requirements=relation["requirements"]
    require(isinstance(requirements,list) and bool(requirements),"A feasible proposal must declare its observation requirements")
    for row in requirements:
        require(isinstance(row,dict) and set(row)=={"source_fields","availability","support","fallback"}
            and strings(row["source_fields"],True) and set(row["source_fields"]).issubset(INPUTS)
            and text(row["support"]) and text(row["fallback"]),"Relation requests an inadmitted input or incomplete support/fallback")
        require(row["availability"] in {"provided_scene","derivable_scene"},"Unavailable observations cannot support this executable proposal")
    return value


@dataclass(frozen=True)
class CoverageNomination:
    view:dict
    identity:str
    @property
    def proposal_id(self):return self.identity
    def generation_view(self):return plain(self.view)


@dataclass(frozen=True)
class CoverageRequest:
    incumbent:CandidateArtifact
    proposal:CoverageNomination
    feature_evidence:tuple[FeatureEvidence,...]
    def to_dict(self):
        return dict(incumbent=self.incumbent.construction_view(),input_only_request=self.proposal.generation_view(),
            feature_evidence_candidate_id=self.incumbent.candidate_id,feature_evidence=[row.feature_view() for row in self.feature_evidence])


@dataclass(frozen=True)
class CoverageRepair:
    generation:CoverageRequest
    candidate:CandidateArtifact|None
    issues:tuple[str,...]
    def to_dict(self):
        return {**self.generation.to_dict(),"candidate":self.candidate.construction_view() if self.candidate else None,
            "technical_issues":list(self.issues),"instruction":"Repair technical realization only; preserve the exact input-only nomination and all original outputs."}


class CoverageLLM(UrbanSemanticLLM):
    def __init__(self,directory,profile,config):super().__init__(directory,profile);self.config=config
    def ask(self,*args,**kwargs):
        now=datetime.now(timezone.utc)
        require(now<min(urban.HARD_STOP,datetime.fromisoformat(self.config["due_utc"].replace("Z","+00:00")),
            datetime.fromisoformat(self.config["api_cutoff_utc"].replace("Z","+00:00"))),"Coverage API/hard cutoff passed")
        return super().ask(*args,**kwargs)
    def realization_plan(self,name,request,**kwargs):
        request_hash=content_hash(request.to_dict())
        cache_path=Path(self.directory)/"validated_coverage_plans"/(request.proposal.proposal_id+".json")
        if cache_path.is_file():
            saved=load(cache_path)
            require(saved.get("request_hash")==request_hash and saved.get("plan_hash")==content_hash(saved["plan"]),
                "Saved validated coverage plan belongs to another request or changed content")
            plan=saved["plan"]
        else:
            plan=super().realization_plan(name,request,**kwargs)
        validate_plan(plan)
        existing=set(mapping_columns(request.incumbent.feature_mapping))
        new=[name for row in plan["new_feature_blocks"] for name in row["feature_names"]]
        if (plan["operation"]!="add" or plan["drop_features"] or not new or set(new)&existing
                or set(plan["declared_changed_features"])!=set(new)):
            raise ContractValidationError({"stage":"feature_plan","errors":["Input-only pilot permits one supplementary relation: operation add, no drops/replacements, all original outputs preserved, declared changes exactly the new names."]})
        urban.save_exact(cache_path,dict(request_hash=request_hash,plan_hash=content_hash(plan),plan=plan))
        return plan


def verify_config(config):
    require(config.get("schema")==SCHEMA and config.get("construction") is False and config.get("development_revision") is False,
        "Coverage pilot requires C and D disabled")
    require(all(type(config.get(k)) is int and config[k]==1 for k in ("maximum_reviews","maximum_ordinary_technical_repairs")),"Coverage allowance changed")
    freeze=load(config["source_freeze"])
    require(freeze.get("schema")==SCHEMA+".sources","Wrong coverage source freeze")
    require({(bridge.REPO/p).resolve() for p in REQUIRED_SOURCES}.issubset({Path(r["path"]).resolve() for r in freeze["files"]}),"Coverage freeze omits an implementation dependency")
    for row in freeze["files"]:bridge.checked(row)
    root=CandidateArtifact.load(config["root_candidate"])
    require(root.candidate_id==ROOT_ID,"Coverage must start exact Original16")
    packet=load(bridge.checked(config["initial_evidence_packet"]))
    require(packet["candidate_id"]==root.candidate_id and packet["profile_sha256"]==bridge.file_hash(config["profile"]),"Frozen evidence differs from root/profile")
    evidence=tuple(FeatureEvidence.from_dict(row) for row in packet["evidence"])
    require(bool(evidence) and all(row.provenance.get("candidate_id")==root.candidate_id for row in evidence),"Evidence identifies another recipient")
    output=Path(config["output_dir"]).resolve();shared=Path(config["shared_dir"]).resolve()
    require(output.is_relative_to(bridge.REPO) and not output.is_relative_to(shared) and not shared.is_relative_to(output),"Coverage needs a separate output namespace")
    require(max_projected_path(config)<260,"Coverage output can exceed the Windows path ceiling")
    return root,evidence


def max_projected_path(config):
    output=Path(config["output_dir"])
    paths=[output/"study/candidates"/("a"*64+".json"),output/"cand"/("a"*12+"-"+"b"*8+"-repair")/"bundle/parent/assembled_feature_function.py",
        output/"api"/("candidate-"+"a"*12+"-"+"b"*8+"-repair-code")/"transport/00001_response.json"]
    paths.append(output/"api/validated_coverage_plans"/("a"*64+".json"))
    paths.append(Path(config["shared_dir"])/"qual"/("a"*16)/"supervisor/supervisor_events.jsonl")
    return max(len(str(path)) for path in paths)


def identity(config):
    return dict(config_sha256=content_hash(config),source_freeze=bridge.pin(config["source_freeze"]),
        effective_hard_stop_utc=min(urban.HARD_STOP,datetime.fromisoformat(config["due_utc"].replace("Z","+00:00"))).isoformat())


def review_payload(config,root,evidence):
    adapter=UrbanConstructionAdapter();sources=adapter.sources(config)
    result=dict(incumbent=root.construction_view(),recipient_output_names=list(BASE_COLUMNS)+list(mapping_columns(root.feature_mapping)),
        feature_evidence=[row.feature_view() for row in evidence],observation_contract=adapter.observation_contract(sources))
    FeatureEvidence("observation",result)
    return result


def _saved(config):
    folder=Path(config["output_dir"]);result=load(folder/"formation_result.json")
    require(result["identity"]==identity(config),"Completed coverage identity differs")
    candidate=CandidateArtifact.load(bridge.checked(result["selected_candidate"]))
    require(candidate.candidate_id==result["selected_id"],"Completed coverage selected snapshot differs")
    bridge.checked(result["audit"])
    return result,candidate


def construct(config):
    root,evidence=verify_config(config);folder=Path(config["output_dir"])
    if (folder/"formation_result.json").exists():return _saved(config)[0]
    runtime=urban.UrbanModuleRuntime(config)
    runtime.llm=CoverageLLM(folder/"api",config["profile"],config)
    qualified=runtime.qualify(root)
    require(qualified.valid and qualified.contrast_supported,"Root requires cached common qualification")
    payload=review_payload(config,root,evidence)
    manifest=dict(kind=SCHEMA,identity=identity(config),root_id=root.candidate_id,feature_evidence_ids=[r.evidence_id for r in evidence],
        review_request_hash=content_hash(dict(instruction=INSTRUCTION,payload=payload)),maximum_reviews=1,maximum_ordinary_technical_repairs=1)
    store=StageStore(folder/"study",manifest)
    state=store.load_state() or dict(review=None,review_inflight=False,candidate_id=None,qualification=None,build_inflight=False,repairs=0,repair_candidate_id=None,issues=[],attempts=[],complete=False,status="pending")
    def save(stage):store.checkpoint(state,stage)
    def finish(status,candidate=root):
        state.update(status=status,complete=True);save("formation_completed")
        candidate.save(folder/"selected_candidate.json")
        audit=dict(identity=identity(config),review=state["review"],status=status,selected_id=candidate.candidate_id,
            qualification=state["qualification"],ordinary_technical_repairs=state["repairs"],attempts=state["attempts"],new_learner_fits=0,
            limit="Input-only proposal/qualification is not empirical counterexample occurrence, physical proof or demonstrated utility.")
        urban.save_exact(folder/"formation_audit.json",audit)
        result=dict(schema=SCHEMA+".result",status=status,identity=identity(config),selected_id=candidate.candidate_id,
            selected_candidate=bridge.pin(folder/"selected_candidate.json"),audit=bridge.pin(folder/"formation_audit.json"),new_learner_fits=0,evaluated=False)
        urban.save_exact(folder/"formation_result.json",result);return result
    if state["complete"]:raise CoverageError("Completed checkpoint without result preserved; inspect before continuation")
    if state["review"] is None:
        if state["review_inflight"] and not (folder/"api/coverage-review/parsed_response.json").exists():
            raise CoverageError("Unfinished review preserved; no resubmission")
        state["review_inflight"]=True;save("review_started")
        response=runtime.llm.ask("coverage-review",INSTRUCTION,payload)
        store.write_record("review_responses",content_hash(response),response)
        try:validate_review(response,payload["recipient_output_names"])
        except (ValueError,TypeError,KeyError) as error:
            state["attempts"].append(dict(stage="review_contract",error_type=type(error).__name__))
            return finish("invalid_review")
        state.update(review=response,review_inflight=False);save("review_frozen")
    review=state["review"]
    if review["action"]!="propose":return finish(review["action"])
    relation=review["relation"]
    view=dict(concern=review["counterexample"],hypothesis=relation["surplus_role"],intervention=relation["realization_request"],
        controls=relation["controls"]+["Add only the nominated supplementary relation; preserve every original output, algorithm and input/state contract."],
        scope="relationship",input_only_review_hash=content_hash(review),requirements=relation["requirements"],remaining_uncertainty=relation["remaining_uncertainty"])
    request=CoverageRequest(root,CoverageNomination(view,content_hash(dict(review=review,root_id=root.candidate_id))),evidence)
    while True:
        candidate=runtime.candidate(state["candidate_id"]) if state["candidate_id"] else None
        try:
            if candidate is None:
                state["build_inflight"]=True;save("realization_started")
                old=runtime.candidate(state["repair_candidate_id"]) if state["repair_candidate_id"] else None
                repair=CoverageRepair(request,old,tuple(state["issues"])) if state["repairs"] else None
                candidate=runtime.build(request,repair=repair)
                require(candidate.parent_id==root.candidate_id and candidate.transformation_id!=root.transformation_id,
                    "Ordinary realization changed recipient identity or returned no transformation")
                names=mapping_columns(candidate.feature_mapping);parent=mapping_columns(root.feature_mapping)
                require(names[:len(parent)]==parent and len(names)>len(parent),"Coverage must preserve ordered Original16 and add outputs")
                state.update(candidate_id=candidate.candidate_id,build_inflight=False);save("candidate_frozen")
            if state["qualification"] is None:
                q=runtime.qualify(candidate,request.proposal);state["qualification"]=q.to_dict();save("qualification_completed")
            q=state["qualification"]
            if q["valid"] and q["contrast_supported"]:return finish("qualified",candidate)
            if not q.get("technical_failure"):return finish("unqualified")
            raise CoverageError("Technical bounded qualification failed")
        except Exception as error:
            state["attempts"].append(dict(stage="ordinary_realization",error_type=type(error).__name__))
            interrupted=any(t in type(error).__name__.lower()+str(error).lower() for t in ("timeout","connection","budget","unfinished"))
            if state["repairs"] or interrupted:return finish("realization_failed")
            state.update(repairs=1,repair_candidate_id=candidate.candidate_id if candidate is not None else None,candidate_id=None,qualification=None,build_inflight=False,
                issues=list(error.safe_issues) if isinstance(error,ContractValidationError) else [type(error).__name__+": technical realization failed; preserve exact nomination"])
            save("ordinary_repair_reserved")


def evaluate(config,release_path):
    verify_config(config);result,candidate=_saved(config)
    require(result["status"]=="qualified" and candidate.candidate_id!=ROOT_ID,"No qualified changed coverage artifact to evaluate")
    release=load(release_path)
    require(release.get("approved") is True and release.get("candidate_id")==candidate.candidate_id
        and release.get("config_sha256")==content_hash(config)
        and release.get("formation_result_sha256")==bridge.file_hash(Path(config["output_dir"])/"formation_result.json"),"Root evaluation release must bind the exact formation artifact")
    runtime=urban.UrbanModuleRuntime(config);runtime.register(candidate)
    outcome=runtime.evaluate(candidate)
    record=dict(schema=SCHEMA+".external_evaluation",release=bridge.pin(release_path),outcome=outcome.to_dict(),feedback_to_formation=False)
    urban.save_exact(Path(config["output_dir"])/"external_evaluation.json",record);return record


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--config",type=Path,required=True)
    modes=parser.add_mutually_exclusive_group();modes.add_argument("--construct",action="store_true");modes.add_argument("--evaluate",action="store_true")
    parser.add_argument("--evaluation-release",type=Path);args=parser.parse_args(argv);config=load(args.config);verify_config(config)
    require(args.evaluate==(args.evaluation_release is not None),"Only explicit root evaluation accepts its artifact release")
    if not args.construct and not args.evaluate:
        print(json.dumps(dict(status="plan",identity=identity(config),maximum_reviews=1,maximum_ordinary_technical_repairs=1,
            maximum_projected_path_length=max_projected_path(config),automatic_evaluation=False,planned_learner_fits=0),indent=2));return 0
    if args.construct:require(os.environ.get("APROMPT_BUDGET_FILE"),"Coverage construction requires the shared API ledger")
    require(datetime.now(timezone.utc)<min(urban.HARD_STOP,datetime.fromisoformat(config["due_utc"].replace("Z","+00:00"))),"Coverage hard stop passed")
    print(json.dumps(construct(config) if args.construct else evaluate(config,args.evaluation_release),indent=2));return 0


if __name__=="__main__":raise SystemExit(main())
