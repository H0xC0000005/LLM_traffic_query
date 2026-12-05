"""Fresh full Urban formation and its one target-free statistical correction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aprompt.laststand_generation import ROOT, VARIANTS, describe, file_record, phase12, phase3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generation = commands.add_parser("phase12")
    generation.add_argument("--variant", choices=VARIANTS, required=True)
    generation.add_argument("--output-dir", type=Path, required=True)
    generation.add_argument("--task-vars", type=Path, default=ROOT / "templates/semanticurban.yaml")
    generation.add_argument("--template", type=Path, default=ROOT / "templates/template_phase2_dedup.yaml")
    generation.add_argument("--case-bank", type=Path)
    generation.add_argument("--replay-transport", type=Path)
    generation.add_argument("--allow-uncertain-retry", action="store_true")
    generation.add_argument("--plan", action="store_true")
    correction = commands.add_parser("phase3")
    correction.add_argument("--output-dir", type=Path, required=True)
    correction.add_argument("--phase12-dir", type=Path, required=True)
    correction.add_argument("--expert-stats", type=Path, required=True)
    correction.add_argument("--baseline-stats", type=Path, required=True)
    correction.add_argument("--baseline-description", type=Path, required=True)
    correction.add_argument("--replay-transport", type=Path)
    correction.add_argument("--allow-uncertain-retry", action="store_true")
    correction.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.command == "phase12":
        if args.plan:
            print(json.dumps(describe(args.variant, args.task_vars, args.template, args.case_bank), indent=2))
            return
        phase12(args.output_dir, args.variant, args.task_vars, args.template,
                case_bank_path=args.case_bank, replay_directory=args.replay_transport,
                allow_uncertain_retry=args.allow_uncertain_retry)
    else:
        if args.plan:
            print(json.dumps({"phase": "one_target_free_correction", "opportunities": 1,
                "phase12_manifest": file_record(args.phase12_dir / "FORMATION_MANIFEST.json"),
                "expert_stats": file_record(args.expert_stats),
                "baseline_stats": file_record(args.baseline_stats),
                "baseline_description": file_record(args.baseline_description),
                "output_dir": str(args.output_dir.resolve())}, indent=2))
            return
        phase3(args.output_dir, args.phase12_dir, args.expert_stats, args.baseline_stats,
               args.baseline_description, replay_directory=args.replay_transport,
               allow_uncertain_retry=args.allow_uncertain_retry)


if __name__ == "__main__":
    main()
