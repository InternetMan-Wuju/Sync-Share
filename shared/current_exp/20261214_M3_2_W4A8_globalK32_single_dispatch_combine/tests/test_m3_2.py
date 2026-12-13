import importlib.util,json,unittest
from pathlib import Path
CAMP=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('gp2',CAMP/'COMMANDS/gated_planner_v2.py'); gp=importlib.util.module_from_spec(spec);spec.loader.exec_module(gp)

class LogicTests(unittest.TestCase):
 def test_comm_id_remap(self):
  for e in range(256):
   comm=(e//16)*17+(e%16)
   self.assertEqual(comm//17,e//16)
   self.assertEqual(comm%17,e%16)
  self.assertEqual((136//16)*17+(136%16),144)
 def test_critical_path_regression(self):
  self.assertEqual(gp.saving([18,17,15,15,15,15],[9,9,17,15,15,15,15]),1)

class ArtifactTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.plan=json.loads((CAMP/'RESULTS/gated_plan_32k_v2.json').read_text())
  cls.cost=json.loads((CAMP/'RESULTS/split_cost_model_w4a8.json').read_text())
  cls.corr=json.loads((CAMP/'CHECKS/output_correctness_v2.json').read_text())
  cls.ledger=json.loads((CAMP/'CHECKS/task_ledger_validation_v2.json').read_text())
  cls.slots=json.loads((CAMP/'CHECKS/slot_budget_validation_v2.json').read_text())
  cls.hashes=json.loads((CAMP/'CHECKS/plan_hash_validation_v2.json').read_text())
  cls.replay=json.loads((CAMP/'RESULTS/gated_plan_32k_replay_v2.json').read_text())
 def test_split_path(self):
  self.assertTrue(self.cost['single_dispatch_single_combine'])
  self.assertFalse(self.cost['independent_replica_dispatcher'])
  self.assertEqual(self.cost['C_overlap_status'],'OVERLAP_UNSAFE')
 def test_output_correctness(self):
  self.assertTrue(self.corr['ok']); self.assertTrue(self.corr['token_level_match'])
 def test_gate(self):
  self.assertEqual(self.plan['status'],'NOOP')
  self.assertEqual(self.plan['final_stage_status'],'NOOP_AFTER_RECALIBRATION')
  self.assertEqual(self.plan['actions_evaluated'],2230)
  self.assertEqual(self.plan['summary']['accepted_action_count'],0)
  self.assertEqual(self.plan['summary']['K_used'],0)
 def test_validations(self):
  self.assertTrue(self.ledger['ok']);self.assertTrue(self.slots['ok']);self.assertTrue(self.hashes['ok']);self.assertTrue(self.replay['ok'])
 def test_costs_are_measured(self):
  s=self.cost['steady_state']
  self.assertGreater(s['C_dispatch_delta_p95'],0)
  self.assertGreaterEqual(s['C_combine_delta_p95'],0)
  self.assertGreater(s['C_split_total_p95'],0)
  self.assertTrue(self.cost['task_conservation']['ok'])

if __name__=='__main__':unittest.main()
