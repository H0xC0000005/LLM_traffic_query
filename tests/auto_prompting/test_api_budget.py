from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from tests.auto_prompting.aprompt.api_budget import ApiBudget, BudgetExceeded, initialize_budget


class ApiBudgetTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "budget.json"
        initialize_budget(self.path, limit_usd=30,
                          deadline_utc=(datetime.now(timezone.utc) + timedelta(hours=1)).isoformat())
        self.guard = ApiBudget(self.path)

    def tearDown(self):
        self.directory.cleanup()

    def reserve(self, tools=None):
        return self.guard.reserve(model="gpt-6.1-sol", max_output_tokens=32768,
                                  tools=tools, input_payload=[{"role": "user", "content": "a"}])[0]

    def test_timeout_retains_reservation_and_blocks_excess(self):
        for _ in range(2):
            reservation = self.reserve()
            self.guard.failed(reservation, "APITimeoutError")
        with self.assertRaises(BudgetExceeded):
            self.reserve()

    def test_actual_usage_releases_only_unused_reservation(self):
        reservation = self.reserve()
        response = SimpleNamespace(usage={"input_tokens": 1000, "output_tokens": 200},
                                   output=[], id="response", model="gpt-6.1-sol", service_tier="default")
        self.guard.complete(reservation, response)
        import json
        state = json.loads(self.path.read_text())
        self.assertAlmostEqual(state["requests"][0]["accounted_usd"], 0.013)
        self.reserve(tools=[{"type": "web_search"}])

    def test_unknown_usage_keeps_full_bound(self):
        reservation = self.reserve(tools=[{"type": "web_search"}])
        self.guard.complete(reservation, SimpleNamespace(usage=None))
        with self.assertRaises(BudgetExceeded):
            self.reserve()

    def test_model_or_unpriced_tool_rejected(self):
        with self.assertRaises(BudgetExceeded):
            self.guard.reserve(model="other", max_output_tokens=100)
        with self.assertRaises(BudgetExceeded):
            self.reserve(tools=[{"type": "code_interpreter"}])

    def test_elapsed_deadline_prevents_new_query(self):
        import json
        state = json.loads(self.path.read_text())
        state["deadline_utc"] = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
        self.path.write_text(json.dumps(state))
        with self.assertRaises(BudgetExceeded):
            self.reserve()

    def test_absent_deadline_allows_cost_bounded_query(self):
        import json
        state = json.loads(self.path.read_text())
        state["deadline_utc"] = None
        self.path.write_text(json.dumps(state))
        self.assertTrue(self.reserve())

    def test_requested_tool_cap_can_stay_below_accounting_ceiling(self):
        import json
        state = json.loads(self.path.read_text())
        state.update(limit_usd=150, tool_call_ceiling=4, requested_tool_call_limit=1)
        self.path.write_text(json.dumps(state))
        reservation, requested_limit = self.guard.reserve(model="gpt-6.1-sol", max_output_tokens=32768,
                                                        tools=[{"type": "web_search"}])
        self.assertEqual(requested_limit, 1)
        updated = json.loads(self.path.read_text())
        self.assertGreater(updated["requests"][0]["reserved_usd"], 50)

    def test_negative_usage_never_releases_reservation(self):
        import json
        reservation = self.reserve()
        self.guard.complete(reservation, SimpleNamespace(usage={"input_tokens":-1,"output_tokens":1},output=[]))
        state = json.loads(self.path.read_text())
        self.assertEqual(state["requests"][0]["accounted_usd"], state["requests"][0]["reserved_usd"])

    def test_unexpected_service_tier_stops_new_queries(self):
        reservation = self.reserve()
        self.guard.complete(reservation, SimpleNamespace(usage={"input_tokens":1,"output_tokens":1},
                            output=[], model="gpt-6.1-sol", service_tier="priority"))
        with self.assertRaises(BudgetExceeded):
            self.reserve()


if __name__ == "__main__":
    unittest.main()
