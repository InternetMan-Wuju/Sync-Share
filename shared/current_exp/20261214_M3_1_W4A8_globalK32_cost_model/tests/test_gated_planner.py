import importlib.util
import json
import unittest
from pathlib import Path

CAMP = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gated_planner", CAMP / "COMMANDS/gated_planner.py")
gp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gp)


class CriticalPathRegression(unittest.TestCase):
    def test_real_bottleneck_saving_is_one(self):
        before = [18, 17, 15, 15, 15, 15]
        after = [9, 9, 17, 15, 15, 15, 15]
        self.assertEqual(max(before), 18)
        self.assertEqual(max(after), 17)
        self.assertEqual(gp.critical_path_saving(before, after), 1)

    def test_non_improving_move_has_zero_saving(self):
        self.assertEqual(gp.critical_path_saving([18, 17], [18, 18]), 0)


class GatedArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = json.loads((CAMP / "RESULTS/gated_plan_32k.json").read_text())
        cls.ledger = json.loads((CAMP / "CHECKS/task_ledger_validation.json").read_text())
        cls.slots = json.loads((CAMP / "CHECKS/slot_budget_validation.json").read_text())
        cls.hashes = json.loads((CAMP / "CHECKS/plan_hash_validation.json").read_text())
        cls.replay = json.loads((CAMP / "RESULTS/gated_plan_32k_replay.json").read_text())
        cls.cost = json.loads((CAMP / "RESULTS/cost_model_w4a8.json").read_text())

    def test_gate_is_effective_and_noop_without_recovery(self):
        self.assertIn(self.plan["status"], {"NOOP", "GATED_ACTIONS_AVAILABLE"})
        self.assertEqual(self.plan["actions_evaluated"], 2230)
        self.assertLess(self.plan["summary"]["accepted_action_count"], 223)
        if self.plan["status"] == "NOOP":
            self.assertEqual(self.plan["summary"]["accepted_action_count"], 0)
            self.assertEqual(self.plan["reason"], "no_candidate_can_recover_install_cost")

    def test_global_slot_budget(self):
        self.assertTrue(self.slots["ok"])
        self.assertLessEqual(self.slots["slots_used"], self.slots["K_budget"])
        self.assertFalse(self.slots["layer_local_pool_detected"])

    def test_task_ledger(self):
        self.assertTrue(self.ledger["ok"])
        self.assertEqual(self.ledger["rows"], 19200)
        self.assertEqual(self.ledger["conservation_violations"], 0)

    def test_rank_plan_hash(self):
        self.assertTrue(self.hashes["ok"])
        self.assertTrue(self.hashes["rank_plan_hashes_equal"])
        self.assertEqual(len(set(self.hashes["rank_plan_hashes"].values())), 1)

    def test_replay(self):
        self.assertTrue(self.replay["ok"])
        self.assertEqual(self.replay["mode"], "CPU_GATED_PLAN_REPLAY_NO_WEIGHT_TRANSFER")

    def test_cost_model_is_not_silently_complete(self):
        self.assertIn(self.cost["status"], {"COST_MODEL_READY", "COST_MODEL_PARTIAL", "BLOCKED"})
        if self.cost["C_dispatch_delta_p95"] is None or self.cost["C_combine_delta_p95"] is None:
            self.assertEqual(self.cost["status"], "COST_MODEL_PARTIAL")

    def test_old_w8a8_constants_not_used(self):
        forbidden = {0.4245, 0.0164, 0.0001939, 6.415}
        values = {
            self.cost["C_install_p50"], self.cost["C_install_p95"],
            self.cost["C_reuse_p50"], self.cost["C_reuse_p95"],
            self.cost["C_sync_p95"],
        }
        self.assertFalse(forbidden & values)


if __name__ == "__main__":
    unittest.main()
