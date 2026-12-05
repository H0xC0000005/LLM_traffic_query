"""Explicit Urban semantic-module recipes; default is metadata-only planning.

Roles use their API interpreter. Qualification and evaluation are separate,
guarded base-interpreter subprocesses. No tabular/energy adapter is imported.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))

from experiments.semanticurban import development_feedback as bridge
from experiments.semanticurban.construction_adapter import UrbanConstructionAdapter
from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact, FeatureEvidence, MetricEvidence, ModuleFlags, QualificationEvidence, plain
from tests.auto_prompting.aprompt.semantic_llm import write_json
from tests.auto_prompting.aprompt.contracts import ContractValidationError
from tests.auto_prompting.aprompt.urban_llm import UrbanSemanticLLM, validate_plan, validate_code
from tests.auto_prompting.aprompt.urban_realization import RealizationSpec, mapping_columns, materialize_candidate, realize_candidate

HARD_STOP = datetime(2026,12,3,20,50,tzinfo=timezone.utc)
DEFAULT_LIMITS = dict(startup_available_gib=36,max_tree_rss_gib=6,min_available_gib=8,wall_seconds=5400,poll_seconds=0.1,progress_seconds=5)


def load(path):
    path=Path(path);text=path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() in {".yaml",".yml"}:
        import yaml
        return yaml.safe_load(text)
    return json.loads(text)


def save_exact(path,value):
    path=Path(path)
    if path.exists():
        if load(path)!=plain(value):raise ValueError("Saved immutable Urban record differs: "+path.name)
    else:write_json(path,plain(value))


def run_small(command,*,timeout,log=None):
    environment={**os.environ,"PYTHONDONTWRITEBYTECODE":"1","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","CUDA_VISIBLE_DEVICES":""}
    result=subprocess.run([str(x) for x in command],cwd=ROOT,env=environment,capture_output=True,text=True,
        encoding="utf-8",errors="replace",timeout=timeout,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    if log:save_exact(log,dict(command=[str(x) for x in command],returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    return result


def merge_mapping(parent,plan):
    """Preserve untouched blocks and reindex a complete variable-width mapping."""
    new=plan.get("new_feature_blocks") or []
    if not isinstance(new,list):
        raise ContractValidationError({"stage":"feature_plan","errors":["new_feature_blocks must be a list of complete output mapping blocks."]})
    names=[]
    for block in new:
        columns=block.get("feature_names") if isinstance(block,dict) else None
        dimensions=block.get("dimensions") if isinstance(block,dict) else None
        if (not isinstance(columns,list) or not columns or any(not isinstance(name,str) or not name for name in columns)
                or not isinstance(dimensions,list) or any(not isinstance(d,dict) for d in dimensions)
                or len(dimensions)!=len(columns) or {d.get("name") for d in dimensions}!=set(columns)):
            raise ContractValidationError({"stage":"feature_plan","errors":["Each new_feature_blocks item must have nonempty feature_names and exactly one named dimension for every output."]})
        names.extend(columns)
    if len(names)!=len(set(names)):
        raise ContractValidationError({"stage":"feature_plan","errors":["new_feature_blocks output names must be unique across the complete change."]})
    replaced={name for block in new for name in block["feature_names"]}|set(plan.get("drop_features") or [])
    blocks=[]
    for old in plain(parent.feature_mapping)["blocks"]:
        names=old["feature_names"]
        dimensions={row.get("name",names[row["index"]-old["feature_indices"]["start"]]):row for row in old.get("dimensions",[])}
        kept=[name for name in names if name not in replaced]
        if kept:blocks.append({**old,"feature_names":kept,"dimensions":[dict(dimensions[name]) for name in kept]})
    blocks.extend(plain(new));index=0
    for block in blocks:
        names=block["feature_names"];dims={row["name"]:row for row in block["dimensions"]}
        block["dimensions"]=[{**dims[name],"index":index+offset,"name":name} for offset,name in enumerate(names)]
        block["feature_indices"]={"start":index,"end":index+len(names)};index+=len(names)
    mapping_columns(blocks)
    return blocks


class UrbanModuleRuntime:
    def __init__(self,config):
        self.config=dict(config);self.directory=Path(config["output_dir"]).resolve();self.shared=Path(config["shared_dir"]).resolve()
        self.directory.mkdir(parents=True,exist_ok=True);self.shared.mkdir(parents=True,exist_ok=True)
        self.llm=UrbanSemanticLLM(self.directory/"api",config["profile"])
        self.construction_adapter=UrbanConstructionAdapter()
        self.jobs={};self.qualifications={};self.root=CandidateArtifact.load(config["root_candidate"])
        self.register(self.root)

    def register(self,candidate):
        if not isinstance(candidate,CandidateArtifact):raise TypeError("Expected frozen CandidateArtifact")
        candidate.save(self.shared/"candidates"/(candidate.candidate_id+".json"))
        return candidate

    def candidate(self,identity):
        if not isinstance(identity,str) or len(identity)!=64 or any(c not in "0123456789abcdef" for c in identity):
            raise ValueError("Invalid parent candidate identity")
        value=CandidateArtifact.load(self.shared/"candidates"/(identity+".json"))
        if value.candidate_id!=identity:raise ValueError("Candidate registry identity differs")
        return value

    def snapshot(self,candidate):
        self.register(candidate)
        return materialize_candidate(candidate)

    def _build_job(self,candidate,output,*,parent_job=None,parent_feature_manifest=None):
        snapshot=self.snapshot(candidate)
        return bridge.build_job(candidate_id=candidate.candidate_id,extractor=snapshot.extractor,mapping=snapshot.mapping,
            reference_plan=self.config["reference_plan"],dataset_root=self.config["dataset_root"],output_dir=output,
            interpreter=self.config["python_urban"],dependency_files=snapshot.dependency_files,parent_job=parent_job,
            parent_feature_manifest=parent_feature_manifest,export_feature_statistics=True)

    def qualification_job(self,candidate):
        # This job is NEVER executed by run_job. Bounded qualification uses the
        # standalone extractor; it has no full-cache dependency or RF call.
        folder=self.shared/"qual"/candidate.candidate_id[:16]
        job=self._build_job(candidate,folder/"unused-evaluation")
        save_exact(folder/"qualification.job.json",job)
        save_exact(folder/"observation_sources.json",self.construction_adapter.sources(self.config))
        return job

    def job(self,candidate):
        if candidate.candidate_id in self.jobs:
            bridge.verify_job(self.jobs[candidate.candidate_id]);return self.jobs[candidate.candidate_id]
        parent_job=parent_manifest=None
        if candidate.parent_id:
            parent=self.candidate(candidate.parent_id)
            parent_job=self.job(parent)
            parent_manifest=Path(parent_job["output_dir"])/"feature_manifest.json"
            if not parent_manifest.is_file():
                raise RuntimeError("Verified parent features are not materialized; qualification cannot launch that dependency")
        folder=self.shared/"eval"/candidate.candidate_id[:16]
        job=self._build_job(candidate,folder/"result",parent_job=parent_job,parent_feature_manifest=parent_manifest)
        save_exact(folder.with_suffix(".job.json"),job)
        self.jobs[candidate.candidate_id]=job
        return job

    def _supervised(self,command,folder,*,heavy,limits,job_id):
        folder=Path(folder);spec_path=folder.with_suffix(".supervisor.json")
        spec=dict(job_id=job_id,argv=[str(x) for x in command],cwd=str(ROOT),output_root=str(folder),
            due_utc=self.config["due_utc"],start_before_utc=self.config.get("start_before_utc",self.config["due_utc"]),
            heavy=heavy,native_num_threads_zero=False,limits=limits)
        save_exact(spec_path,spec)
        if (folder/"supervisor.started.json").exists():
            raise RuntimeError("Existing unfinished Urban worker attempt preserved; no automatic restart")
        result=run_small([self.config["python_supervisor"],"-m","experiments.feature_workflow.supervise","--job-spec",spec_path,"--run"],
            timeout=float(limits["wall_seconds"])+30,log=folder.with_suffix(".process.json"))
        if result.returncode:raise RuntimeError("Guarded Urban worker stopped or failed; partial outputs preserved")

    def qualify(self,candidate,proposal=None):
        folder=self.shared/"qual"/candidate.candidate_id[:16]
        reuse=self.config.get("qualification_reuse",{}).get(candidate.candidate_id)
        if reuse:
            job=load(reuse["job"]);bridge.verify_job(job)
            expected=self._build_job(candidate,job["output_dir"],parent_job=job.get("parent_job"),
                parent_feature_manifest=job.get("parent_feature_manifest",{}).get("path") if job.get("parent_feature_manifest") else None)
            if expected!=job:raise ValueError("Reused qualification job differs from the exact candidate/current protocol")
            receipt_path=Path(reuse["receipt"])
            sources=self.construction_adapter.sources(self.config)
            identity=dict(job=bridge.pin(reuse["job"]),receipt=bridge.pin(receipt_path),observation_sources=sources)
            record=folder/"qualification_reuse.json"
            if not record.exists():
                # Verify observation FILE bytes once when importing this exact
                # completed qualification. No labels or extractor are opened.
                for scene in sources["scenes"]:
                    for name in ("points","colors","intensity"):bridge.checked(scene[name])
            save_exact(record,identity)
        else:
            job=self.qualification_job(candidate);receipt_path=folder/"qualification_receipt.json"
        if not reuse and not receipt_path.is_file():
            command=[self.config["python_urban"],"-m","experiments.semanticurban.qualify_semantic_candidate","--job",folder/"qualification.job.json",
                "--fixture",self.config["construction_fixture"],"--output-dir",folder,"--max-queries-per-scene",str(self.config.get("qualification_max_queries_per_scene",64))]
            limits=dict(startup_available_gib=12,max_tree_rss_gib=3,min_available_gib=8,wall_seconds=300,poll_seconds=0.1,progress_seconds=5)
            try:self._supervised(command,folder/"supervisor",heavy=False,limits=limits,job_id="urban-qualification-"+candidate.candidate_id[:16])
            except RuntimeError:
                if not receipt_path.is_file():
                    return QualificationEvidence(candidate.candidate_id,False,False,issues=("Bounded qualification did not complete",),technical_failure=True)
        if not reuse:
            progress_path=folder/"supervisor/progress.json"
            progress=load(progress_path) if progress_path.is_file() else {}
            if progress.get("status")!="completed" or progress.get("returncode")!=0 or progress.get("guard") is not None:
                return QualificationEvidence(candidate.candidate_id,False,False,issues=("Bounded qualification lacks successful guard completion",),technical_failure=True)
        receipt=load(receipt_path);computation=receipt.get("computation_evidence",{})
        if (receipt.get("status")!="qualified" or computation.get("candidate_id")!=candidate.candidate_id
                or computation.get("valid") is not True
                or receipt.get("job",{}).get("evaluation_id")!=job["evaluation_id"]
                or receipt.get("fixture",{}).get("sha256")!=bridge.file_hash(self.config["construction_fixture"])
                or receipt.get("worker",{}).get("sha256")!=bridge.file_hash(ROOT/"experiments/semanticurban/qualify_semantic_candidate.py")
                or computation.get("columns")!=list(mapping_columns(candidate.feature_mapping))
                or computation.get("label_access") is not False or computation.get("learner_fits")!=0):
            raise ValueError("Bounded Urban receipt does not match its frozen source/fixture contract")
        if receipt.get("distribution_evidence",{}).get("candidate_id")!=candidate.candidate_id:
            raise ValueError("Qualification distributions identify another candidate")
        counts=computation.get("per_scene_queries",[])
        if (not 1<=computation.get("scenes",0)<=3 or len(counts)!=computation["scenes"]
                or any(type(n) is not int or not 1<=n<=self.config.get("qualification_max_queries_per_scene",64) for n in counts)
                or sum(counts)!=computation.get("queries")
                or receipt["distribution_evidence"].get("n_rows")!=computation["queries"]):
            raise ValueError("Bounded qualification row/count contract differs")
        self.qualifications[candidate.candidate_id]=receipt
        return QualificationEvidence(candidate.candidate_id,True,True,checks=("finite_float32","query_order_and_batch_invariance","scene_cache_boundaries","parent_output_preservation"))

    def feature_evidence(self,candidate):
        qualified=self.qualify(candidate)
        if not qualified.valid:raise ValueError("Feature evidence requires completed bounded qualification")
        receipt=self.qualifications[candidate.candidate_id];comp=receipt["computation_evidence"]
        stats=receipt["distribution_evidence"]
        # Full query-distribution files can replace fixture statistics, but no
        # outcome record is read here and no job is materialized as a side effect.
        record=self.shared/"eval"/(candidate.candidate_id[:16]+".job.json")
        if record.is_file():
            job=load(record);bridge.verify_job(job)
            path=Path(job["output_dir"])/"feature_statistics.json"
            if path.is_file():
                full=load(path)
                if (full.get("candidate_id")!=candidate.candidate_id or full.get("evaluation_id")!=job["evaluation_id"]
                        or full.get("n_rows")!=job["n_dev"] or set(full.get("columns",{}))!=set(mapping_columns(candidate.feature_mapping))):
                    raise ValueError("Full Urban feature observations differ from the frozen candidate/job")
                stats=full
        if set(stats.get("columns",{}))!=set(mapping_columns(candidate.feature_mapping)):
            raise ValueError("Feature statistics columns differ from the candidate mapping")
        distributions=[{"feature":name,**stats["columns"][name]} for name in mapping_columns(candidate.feature_mapping)]
        provenance={"candidate_id":candidate.candidate_id,"scope":stats["population"]}
        return (FeatureEvidence("computation_checks",{"queries":comp["queries"],"scenes":comp["scenes"],"checks":comp["checks"]},
                                {"candidate_id":candidate.candidate_id}),
                FeatureEvidence("feature_statistics",{"n_rows":stats["n_rows"],"distributions":distributions},provenance))

    @staticmethod
    def outcome(payload):
        keys=("candidate_id","evaluation_id","protocol_id","split","arm","metric_name","direction","value","n_fit","n_dev","metric_scope","units","value_bounds","status","costs")
        data={key:payload[key] for key in keys}
        data["costs"]={key:value for key,value in data["costs"].items() if type(value) in (int,float) and math.isfinite(value) and value>=0}
        if (data["metric_name"],data["direction"],data["metric_scope"],data["units"],list(data["value_bounds"])) != ("pooled_miou","maximize","pooled 23-class development","fraction",[0,1]):
            raise ValueError("Urban outcome objective differs from the frozen metric contract")
        return MetricEvidence(**data)

    def recover(self,candidate):
        record=self.shared/"eval"/(candidate.candidate_id[:16]+".job.json")
        if not record.is_file():return None
        job=load(record);bridge.verify_job(job)
        if job["candidate_id"]!=candidate.candidate_id:raise ValueError("Saved evaluation candidate differs")
        # Re-resolve dependencies and source pins before accepting shared reuse.
        if self.job(candidate)!=job:raise ValueError("Recovered evaluation job differs from its frozen resolution")
        result=Path(job["output_dir"])/"learner_result.json"
        if not result.is_file():return None
        progress_path=Path(job["output_dir"]).parent/"progress.json"
        progress=load(progress_path) if progress_path.is_file() else {}
        if progress.get("status")!="completed" or progress.get("returncode")!=0 or progress.get("guard") is not None:return None
        return self.outcome(bridge.ingest_result(job))

    def evaluate(self,candidate):
        old=self.recover(candidate)
        if old:return old
        if not self.qualify(candidate).valid:raise ValueError("An Urban evaluation requires bounded qualification")
        if candidate.parent_id:
            parent=self.candidate(candidate.parent_id)
            parent_record=self.shared/"eval"/(parent.candidate_id[:16]+".job.json")
            parent_features=None
            if parent_record.is_file():parent_features=Path(load(parent_record)["output_dir"])/"feature_manifest.json"
            if parent_features is None or not parent_features.is_file():
                if parent.candidate_id!=self.root.candidate_id:
                    raise RuntimeError("A changed parent lacks evaluated feature caches; refusing an unplanned parent fit")
                self.evaluate(parent)  # Explicit exact-root dependency: archived outcome, zero new RF fits.
        job=self.job(candidate);folder=Path(job["output_dir"]).parent
        limits={**DEFAULT_LIMITS,**self.config.get("resource_limits",{})}
        self._supervised([self.config["python_urban"],"-m","experiments.semanticurban.development_feedback","--job",folder.with_suffix(".job.json"),"--run"],
            folder,heavy=True,limits=limits,job_id="urban-evaluation-"+candidate.candidate_id[:16])
        result=self.recover(candidate)
        if result is None:raise RuntimeError("Urban worker exited without a verified completed result")
        save_exact(folder/"admitted_outcome.json",result.to_dict())
        return result

    def build(self,request,*,repair=None,construction_result=None):
        self.register(request.incumbent)
        suffix=request.proposal.proposal_id[:12]+"-"+request.incumbent.candidate_id[:8]+("-repair" if repair is not None else "")
        name="candidate-"+suffix;destination=self.directory/"cand"/suffix
        if (destination/"candidate.json").exists():
            candidate=CandidateArtifact.load(destination/"candidate.json")
            if plain(candidate.provenance.get("construction"))!=plain(construction_result):
                raise ValueError("Replayed realization changed its frozen construction selection")
            return self.register(candidate)
        if repair is None:
            plan=self.llm.realization_plan(name+"-plan",request,construction_result=construction_result)
        elif repair.candidate is not None:
            plan=plain(repair.candidate.provenance)["realization_plan"]
        else:
            plan=self.llm.realization_plan(name+"-plan",request,construction_result=construction_result,technical_issues=repair.issues)
        checked_plan=validate_plan(plan);mapping=merge_mapping(request.incumbent,plan)
        payload=dict(incumbent=request.incumbent.construction_view(),selected_plan=plan,final_feature_names=list(mapping_columns(mapping)))
        if repair is not None:payload["technical_repair"]=repair.to_dict()
        code=self.llm.synthesize_delta(name+"-code",payload);checked_code=validate_code(code,plan)
        try:
            spec=RealizationSpec(operation=plan["operation"],change_code=code["change_code"],output_mapping=mapping,
                declared_changed_features=tuple(plan["declared_changed_features"]),drop_features=tuple(plan.get("drop_features") or []),topics=tuple(plan["topics"]),
                plans={"parent":plain(request.incumbent.plans),"targeted_plan":plan["feature_plan"]},
                new_topic_metadata={"summary":plan["summary"],"prospective_request":request.proposal.generation_view()})
        except SyntaxError as error:
            raise ContractValidationError({"stage":"expert_code","errors":["Urban delta has invalid Python syntax at line "+str(error.lineno)+"."]}) from error
        except ValueError as error:
            # This is only trusted AST/schema validation, before any generated
            # program executes. Its messages contain no observations/learner data.
            raise ContractValidationError({"stage":"expert_code","errors":["Urban delta declaration: "+str(error)]}) from error
        candidate=realize_candidate(request.incumbent,spec,artifact_dir=destination,
            provenance={"realization_plan":plan,"plan_contract":checked_plan,"code_contract":checked_code,"role":"ordinary_urban_targeted_realization",
                "request_id":name,"technical_repair":repair is not None,**({"construction":plain(construction_result)} if construction_result is not None else {})})
        materialize_candidate(candidate);self.register(candidate)
        return candidate


ModuleRuntime=UrbanModuleRuntime


def frozen_initial_evidence(runtime,candidate,name):
    """Preserve the exact prospective packet across later statistics exports."""
    path=runtime.directory/(name+".json")
    identity=dict(candidate_id=candidate.candidate_id,profile_sha256=sha256(Path(runtime.config["profile"]).read_bytes()).hexdigest())
    if path.is_file():
        record=load(path)
        if any(record.get(key)!=value for key,value in identity.items()):
            raise ValueError("Frozen initial Urban observations changed candidate/profile")
        return tuple(FeatureEvidence.from_dict(item) for item in record["evidence"])
    evidence=runtime.feature_evidence(candidate)
    save_exact(path,{**identity,"evidence":[item.to_dict() for item in evidence]})
    return evidence


def execute(config):
    flags=ModuleFlags(construction=config["construction"],development_revision=config["development_revision"])
    runtime=UrbanModuleRuntime(config);initial=runtime.root;evidence=frozen_initial_evidence(runtime,initial,"root_feature_evidence");construction=None
    if flags.construction:
        from tests.auto_prompting.aprompt.semantic_construction import construct_candidate, finalized_construction_receipt
        construction=construct_candidate
        if config.get("construction_initial"):
            initial=runtime.register(CandidateArtifact.load(config["construction_initial"]))
        else:initial=construction(runtime,initial,evidence,name="initial-construction")
        evidence=frozen_initial_evidence(runtime,initial,"initial_feature_evidence")
    if flags.development_revision:
        from tests.auto_prompting.aprompt.development_revision import RevisionController, RevisionPolicy
        def generator(request):
            if construction is None:return runtime.build(request)
            name="challenger-"+request.proposal.proposal_id[:12]
            candidate=construction(runtime,request.incumbent,request.feature_evidence,name=name,proposal=request.proposal)
            receipt=finalized_construction_receipt(runtime,name)
            if receipt["classification"]!="constructed":
                raise RuntimeError("Construction did not realize this requested challenger ("+receipt["disposition"]+"); no representation was evaluated")
            return candidate
        controller=RevisionController(runtime.directory/"revision",flags=flags,policy=RevisionPolicy(metric_name="pooled_miou",direction="maximize"),
            proposer=lambda request:runtime.llm.propose("opportunity-"+str(request.opportunity),request,construction_enabled=flags.construction),
            generator=generator,qualifier=runtime.qualify,evaluator=runtime.evaluate,
            repair=None if construction is not None else lambda request:runtime.build(request.generation,repair=request),
            assessor=lambda request:runtime.llm.assess("assessment-"+request.challenger.candidate_id[:12],request),
            evaluation_recovery=runtime.recover,feature_evidence_provider=runtime.feature_evidence,
            protocol_manifest={"config":config,"profile_sha256":sha256(Path(config["profile"]).read_bytes()).hexdigest()})
        result=controller.run(initial,initial_evidence=runtime.recover(initial),feature_evidence=evidence)
        selected=result.selected;output=result.to_dict()
    else:
        selected=initial;output={"selected_id":selected.candidate_id,"outcome":runtime.evaluate(selected).controller_view(),
            "recipe":"construction_only" if flags.construction else "ordinary_control"}
    runtime.register(selected);selected.save(runtime.directory/"selected_candidate.json");save_exact(runtime.directory/"result.json",output)
    print(json.dumps(output,indent=2,allow_nan=False));return output


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--config",type=Path,required=True)
    mode=parser.add_mutually_exclusive_group();mode.add_argument("--plan",action="store_true");mode.add_argument("--run",action="store_true")
    args=parser.parse_args(argv);config=load(args.config)
    flags=ModuleFlags(construction=config["construction"],development_revision=config["development_revision"])
    if not args.run:
        print(json.dumps(dict(mode="plan",flags=flags.to_dict(),root_candidate=config["root_candidate"],output_dir=config["output_dir"],
            metric_name="pooled_miou",direction="maximize",max_challenger_opportunities=2 if flags.development_revision else 0,
            expected_RF_fits_per_new_representation=1,new_api_or_training=False),indent=2));return 0
    if not os.environ.get("APROMPT_BUDGET_FILE"):raise ValueError("Live Urban modules require the shared API budget ledger")
    due=datetime.fromisoformat(config["due_utc"].replace("Z","+00:00"))
    if due.tzinfo is None or due>HARD_STOP or datetime.now(timezone.utc)>=due:raise ValueError("Urban execution deadline is invalid or reached")
    execute(config);return 0


if __name__=="__main__":raise SystemExit(main())
