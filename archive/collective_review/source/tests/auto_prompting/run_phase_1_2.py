from __future__ import annotations

import argparse
from pathlib import Path

from aprompt.llm import DryRunClient, OpenAIResponsesClient
from aprompt.orchestrator import TopicFormationOrchestrator
from aprompt.topic_to_code_orchestrator import TopicToCodeOrchestrator
from aprompt.topic_replay import restore_topic_prefix, save_topic_prefix
from aprompt.io_utils import write_yaml
from dataclasses import asdict
import time


def main() -> None:
    start_time = time.time()
    parser = argparse.ArgumentParser(description="Run topic formation and topic-to-code prompting.")
    parser.add_argument("--template", required=True, help="Path to prompt template YAML.")
    parser.add_argument("--task-vars", required=True, help="Path to task variable YAML.")
    parser.add_argument("--run-dir", default="runs/run_001", help="Directory for logs and final output.")
    parser.add_argument("--num-experts", type=int, default=5)
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--max-refine-count", type=int, default=1)
    parser.add_argument(
        "--model-meta",
        default="gpt5.1",
        choices=["gpt5.1", "gpt4.1"],
        help="Simple model profile. gpt5.1 uses reasoning effort medium; gpt4.1 omits reasoning.",
    )
    parser.add_argument(
        "--feature-plan-web-search",
        action="store_true",
        help="Enable OpenAI web_search tool for expert scenario-specific feature-plan prompts.",
    )
    parser.add_argument(
        "--assembler-web-search",
        action="store_true",
        help="Enable OpenAI web_search tool for assembler implementation/API resolution.",
    )
    parser.add_argument("--model", default=None, help="Optional exact OpenAI model override.")
    parser.add_argument("--reasoning-effort", help="Override the model profile's reasoning effort.")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument("--request-timeout-seconds", type=float)
    parser.add_argument("--api-max-retries", type=int)
    parser.add_argument("--non-interactive", action="store_true", help="Do not stop for manual review.")
    parser.add_argument("--dry-run", action="store_true", help="Use no-cost mock LLM responses to test control flow.")
    parser.add_argument("--workflow-variant", choices=["reference", "contract", "b-fixed", "b-full"], default="reference",
                        help="Opt-in refinement; the default preserves the legacy generation flow.")
    parser.add_argument("--topic-state-from", type=Path,
                        help="Replay an exact saved topic/message prefix for a matched ablation; not a new topic draw.")
    parser.add_argument("--preserve-assembler-plans", action="store_true",
                        help="Enable the common assembler-plan propagation repair, independently of contract metadata checks.")
    parser.add_argument("--record-raw-responses", action="store_true",
                        help="Preserve every raw response before parsing, including failed attempts.")
    args = parser.parse_args()

    if args.dry_run:
        if args.workflow_variant == "reference":
            llm = DryRunClient()
        else:
            from aprompt.refinement_dry_run import RefinementDryRunClient
            llm = RefinementDryRunClient(num_experts=args.num_experts, workflow_variant=args.workflow_variant)
    else:
        llm = OpenAIResponsesClient(
            model=args.model,
            model_meta=args.model_meta,
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
            store=False,
            reasoning_effort=args.reasoning_effort,
            request_timeout_seconds=args.request_timeout_seconds,
            api_max_retries=args.api_max_retries,
        )

    if args.record_raw_responses:
        from aprompt.recording import RecordingClient
        llm = RecordingClient(llm, Path(args.run_dir) / "raw_transport")

    topic_orchestrator = TopicFormationOrchestrator(
        template_path=args.template,
        task_variables_path=args.task_vars,
        llm_client=llm,
        run_dir=Path(args.run_dir),
        num_experts=args.num_experts,
        max_rounds=args.max_rounds,
        interactive=not args.non_interactive,
        max_refine_count=args.max_refine_count,
    )
    if args.topic_state_from is None:
        topic_orchestrator.run()
    else:
        topic_orchestrator.run_dir.mkdir(parents=True, exist_ok=True)
        replay = restore_topic_prefix(args.topic_state_from, topic_orchestrator)
        write_yaml(topic_orchestrator.run_dir / "topic_replay.yaml", replay)
        write_yaml(topic_orchestrator.run_dir / "final_topics.yaml", [asdict(e.current_topic) for e in topic_orchestrator.experts])
    save_topic_prefix(topic_orchestrator.run_dir / "topic_formation_state.json", topic_orchestrator)
    topic_time = time.time()
    print(f">>>>> Topic formation execution time: {topic_time - start_time:.2f} seconds")
    code_orchestrator = TopicToCodeOrchestrator(
        experts=topic_orchestrator.experts,
        template_store=topic_orchestrator.template_store,
        task_variables=topic_orchestrator.task_variables,
        llm_client=llm,
        run_dir=Path(args.run_dir),
        interactive=not args.non_interactive,
        call_index=topic_orchestrator.call_index,
        enable_feature_plan_web_search=args.feature_plan_web_search,
        enable_assembler_web_search=args.assembler_web_search,
        workflow_variant=args.workflow_variant,
        information_contract=topic_orchestrator.task_variables.get("information_contract"),
        baseline_feature_semantics=topic_orchestrator.task_variables.get("baseline_feature_semantics"),
        preserve_assembler_plans=args.preserve_assembler_plans,
    )
    code_orchestrator.run()
    end_time = time.time()
    print(f">>>>> Total execution time: {end_time - start_time:.2f} seconds")


if __name__ == "__main__":
    main()
