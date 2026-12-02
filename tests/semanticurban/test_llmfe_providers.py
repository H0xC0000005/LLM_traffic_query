"""Provider request/usage/budget qualification with injected mock clients only."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from experiments.semanticurban.llmfe_providers import NATIVE_INSTRUCTION, ProviderFailure, ResponsesProvider, make_responses_provider
from experiments.semanticurban.feature_cache import file_sha256
from experiments.semanticurban.llmfe_adapter import prepare_data, selected_plan
from experiments.semanticurban.llmfe_run import run_search
from test_llmfe import synthetic_dataset


class ProviderTests(unittest.TestCase):
    def test_lazy_factory_does_not_create_sdk_client(self):
        with patch.dict(sys.modules,{"openai":None}):
            provider=make_responses_provider()
            self.assertIsNone(provider._client)
            self.assertEqual(provider.provenance()["model"],"gpt-6.1-sol")
            self.assertEqual(provider.provenance()["reasoning_effort"],"high")

    def test_exact_responses_payload_and_usage_record(self):
        response=SimpleNamespace(status="completed",output_text="def modify_features(xyz,rgb,intensity,query_indices,cache=None):\n    return np.empty((len(query_indices),0))\n",id="mock-response",model="gpt-6.1-sol",_request_id="mock-request",usage={"input_tokens":100,"output_tokens":60,"total_tokens":160,"output_tokens_details":{"reasoning_tokens":20}})
        create=Mock(return_value=response)
        client=SimpleNamespace(responses=SimpleNamespace(create=create))
        with tempfile.TemporaryDirectory() as scratch:
            log=Path(scratch)/"usage.jsonl"
            provider=ResponsesProvider(client=client,usage_log=log)
            text=provider("PINNED_NATIVE_TRAINING_PROMPT",{"attempt":2})
            self.assertEqual(text,response.output_text)
            request=create.call_args.kwargs
            self.assertEqual(request["model"],"gpt-6.1-sol")
            self.assertEqual(request["reasoning"],{"effort":"high"})
            self.assertEqual(request["max_output_tokens"],32768)
            self.assertEqual(request["timeout"],120)
            self.assertFalse(request["store"])
            self.assertNotIn("temperature",request)
            self.assertNotIn("tools",request)
            self.assertEqual(request["input"][0]["content"][0]["text"],NATIVE_INSTRUCTION+"PINNED_NATIVE_TRAINING_PROMPT")
            record=json.loads(log.read_text())
            self.assertEqual(record["usage"]["total_tokens"],160)
            self.assertEqual(record["proposal_attempt"],2)
            self.assertEqual(record["transport_attempt"],1)
            self.assertGreaterEqual(record["latency_seconds"],0)

    def test_paid_incomplete_response_does_not_trigger_hidden_redraw(self):
        create=Mock(return_value=SimpleNamespace(status="incomplete",output_text="def partial",usage={"input_tokens":4,"output_tokens":9}))
        provider=ResponsesProvider(client=SimpleNamespace(responses=SimpleNamespace(create=create)),max_retries=2)
        with self.assertRaises(ProviderFailure):
            provider("native",{"attempt":2})
        self.assertEqual(create.call_count,1)
        self.assertEqual(provider.records[0]["usage"]["output_tokens"],9)

    def test_sdk_constructor_disables_untracked_retries(self):
        create=Mock(return_value=SimpleNamespace(status="completed",output_text="    return np.empty((len(query_indices),0))",usage=None))
        constructor=Mock(return_value=SimpleNamespace(responses=SimpleNamespace(create=create)))
        with patch.dict(sys.modules,{"openai":SimpleNamespace(OpenAI=constructor)}):
            provider=ResponsesProvider()
            provider("native",{"attempt":2})
        constructor.assert_called_once_with(timeout=120,max_retries=0)

    def test_transport_failures_consume_literal_proposal_budget_and_hide_details(self):
        with tempfile.TemporaryDirectory() as scratch:
            root=Path(scratch)
            manifest=synthetic_dataset(root)
            plan=selected_plan(root,manifest,file_sha256(manifest),fit_scenes=1,score_scenes=1,points_per_scene=16,seed=155)
            prepared=prepare_data(plan,root/"prepared")
            create=Mock(side_effect=TimeoutError("CREDENTIAL_SENTINEL_DO_NOT_LOG"))
            provider=ResponsesProvider(client=SimpleNamespace(responses=SimpleNamespace(create=create)),max_retries=1,retry_delay_seconds=0,usage_log=root/"usage.jsonl")
            def baseline(request,*args,**kwargs):
                return {"status":"passed","response":{"score":.1,"new_columns":0}}
            with patch("experiments.semanticurban.llmfe_run.execute_worker",side_effect=baseline):
                result=run_search(prepared,root/"search",candidate_limit=3,provider=provider)
            self.assertEqual(result["attempts_consumed"],3)
            self.assertEqual(result["rf_worker_calls"],1)
            self.assertEqual(create.call_count,4)
            self.assertEqual([entry["status"] for entry in result["attempts"]],["passed","provider_or_syntax_error","provider_or_syntax_error"])
            self.assertTrue(result["best"]["no_additions"])
            self.assertNotIn("CREDENTIAL_SENTINEL",(root/"usage.jsonl").read_text())
            self.assertNotIn("CREDENTIAL_SENTINEL",(root/"search/search.json").read_text())
            self.assertEqual(result["provider_settings"]["model"],"gpt-6.1-sol")


if __name__=="__main__":
    unittest.main()
