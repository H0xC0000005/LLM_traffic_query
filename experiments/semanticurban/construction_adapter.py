"""Outcome-free construction hooks for the full-scene Urban probe backend."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import subprocess

from experiments.semanticurban.semantic_probe import ProbeSpec, fixture_sources, hash_file, spec_hash, validate_worker_result
from tests.auto_prompting.aprompt.semantic_study_state import FeatureEvidence, canonical_json

ROOT = Path(__file__).resolve().parents[2]
BACKEND = Path(__file__).with_name("semantic_probe.py")


class UrbanConstructionAdapter:
    probe_instructions = """A probe defines observe(points, colors, intensity, query_indices, *, cache).
points is the COMPLETE immutable observed scene XYZ array (N,3), colors is (N,3)
RGB in 0..255, intensity is (N,), and query_indices gives requested positions.
No scene identity, label, outcome or filesystem path is supplied to this function.
Use positions for alignment, never as emitted predictors. Full observed spatial
context is retained even when only a few queries are requested. numpy and
scipy.spatial are available. Cache only scene-local observation computations.
Keep tree queries/intermediate arrays bounded; do not build all-pairs distances.
max_rows caps INPUT queries over all selected scenes, at most4096; each named
returned vector must have length1..the requested query count for that scene.
Return a dict of at most32 individually named real numeric vectors. For a scalar
counter return a one-element array under its own descriptive name; do not mix
different measurements in a positional vector. Every vector is summarized
separately; no raw vector or point coordinates return. Mean/count of a selected
support query sample is not full-cohort prevalence or evidence of learner utility.
Only admitted numerical imports are allowed. No files, network, environment,
processes, clocks, printing, introspection or input mutation. max_seconds<=60
includes source verification, child startup and computation. No automatic retry.
"""

    def sources(self, config):
        result = fixture_sources(config["construction_fixture"])
        result.update(adapter_sha256=hash_file(__file__), executor_sha256=hash_file(BACKEND),
                      interpreter=str(Path(config["python_urban"]).resolve(strict=True)))
        return result

    def observation_contract(self, sources):
        return dict(interface="observe(points, colors, intensity, query_indices, *, cache)",
            observed_arrays={"points": "complete scene XYZ, metres, shape(N,3)",
                "colors": "aligned RGB, 0..255, shape(N,3)", "intensity": "aligned recorded return strength, shape(N,)"},
            alignment="Explicit query indices address the supplied full scene; never emit indices or identities",
            declared_scene_count=len(sources["scenes"]), query_inventory_count=sources["declared_queries"],
            declared_full_context_points=sources["declared_context_points"] or None,
            max_input_queries=4096, max_named_outputs=32,
            scope="Fixed label-free support scenes/query inventory; summaries are conditional, not population frequencies or task usefulness")

    def validate_probe(self, specification):
        return ProbeSpec.from_dict(specification)

    def execute(self, spec, sources, output_dir, runtime):
        if not isinstance(spec, ProbeSpec):
            spec = self.validate_probe(spec)
        output = Path(output_dir).resolve()
        expected_source = sha256(spec.code.encode()).hexdigest()
        provenance = dict(fixture_sha256=sources["fixture"]["sha256"], probe_source_sha256=expected_source,
                          executor_sha256=sources["executor_sha256"], adapter_sha256=sources["adapter_sha256"])
        if fixture_sources(sources["fixture"]["path"]) != {k:v for k,v in sources.items() if k not in {"adapter_sha256","executor_sha256","interpreter"}}:
            raise ValueError("Pinned Urban observation fixture changed")
        if hash_file(BACKEND) != sources["executor_sha256"] or hash_file(__file__) != sources["adapter_sha256"]:
            raise ValueError("Urban observation implementation changed")
        receipt_path = output / "probe_receipt.json"
        if output.exists() and not receipt_path.is_file():
            return FeatureEvidence("observation", dict(probe_name=spec.name, question=spec.question,
                status="incomplete", error_type="UnfinishedProbeError", scope="Preserved existing attempt; no resubmission"), provenance)
        if not output.exists():
            output.parent.mkdir(parents=True,exist_ok=True)
            marker=output.parent/(".attempt-"+output.name+".json")
            attempt=dict(spec_sha256=spec_hash(spec),fixture_sha256=sources["fixture"]["sha256"])
            if marker.exists():
                if json.loads(marker.read_text())!=attempt:raise ValueError("Urban probe attempt identity differs")
                return FeatureEvidence("observation",dict(probe_name=spec.name,question=spec.question,status="incomplete",
                    error_type="UnfinishedProbeError"),provenance)
            with marker.open("x",encoding="utf-8") as stream:json.dump(attempt,stream)
            spec_path = output.parent / ("probe-spec-"+sha256(canonical_json(spec.to_dict()).encode()).hexdigest()[:20]+".json")
            payload=canonical_json(spec.to_dict())+"\n"
            if spec_path.exists():
                if spec_path.read_text(encoding="utf-8") != payload:
                    raise ValueError("Probe specification file changed")
            else:
                with spec_path.open("x",encoding="utf-8") as stream:stream.write(payload)
            command=[sources["interpreter"],"-u",str(BACKEND),"--spec",str(spec_path),
                     "--fixture",sources["fixture"]["path"],"--output-dir",str(output)]
            try:
                subprocess.run(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                    timeout=float(spec.max_seconds)+20,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),check=False)
            except subprocess.TimeoutExpired:
                subprocess.run([sources["interpreter"],"-u",str(BACKEND),"--stop-owned",str(output/"started.json")],
                    cwd=ROOT,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10,
                    creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),check=False)
            except OSError:
                output.mkdir(parents=True,exist_ok=True)
                failure=dict(status="failed",error_type="ProbeLaunchError",probe_source_sha256=expected_source,
                    fixture=sources["fixture"],executor_sha256=sources["executor_sha256"],spec_sha256=spec_hash(spec),
                    sources={k:v for k,v in sources.items() if k not in {"adapter_sha256","executor_sha256","interpreter"}})
                with receipt_path.open("x",encoding="utf-8") as stream:json.dump(failure,stream)
        if not receipt_path.is_file():
            return FeatureEvidence("observation",dict(probe_name=spec.name,question=spec.question,status="incomplete",
                error_type="UnfinishedProbeError"),provenance)
        receipt=json.loads(receipt_path.read_text(encoding="utf-8"))
        if (receipt.get("probe_source_sha256") != expected_source or receipt.get("fixture") != sources["fixture"]
                or receipt.get("spec_sha256") != spec_hash(spec)
                or receipt.get("executor_sha256") != sources["executor_sha256"]
                or receipt.get("sources") != {k:v for k,v in sources.items() if k not in {"adapter_sha256","executor_sha256","interpreter"}}):
            raise ValueError("Saved Urban probe receipt identity differs")
        summary=dict(probe_name=spec.name,question=spec.question,status=receipt["status"],
            scope="Conditional support observations; no population-frequency or task-usefulness inference")
        if receipt["status"] == "complete":
            result={key:receipt[key] for key in ("status","selection","observations","elapsed_seconds")}
            validate_worker_result(result,spec)
            summary.update(selection=result["selection"],observations=result["observations"])
        else:
            summary["error_type"]=receipt.get("error_type","ProbeFailed")
        return FeatureEvidence("observation",summary,provenance)
