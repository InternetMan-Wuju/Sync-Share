import json,unittest
from pathlib import Path
C=Path(__file__).resolve().parents[1]
class T(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.s=json.loads((C/'RESULTS/overlap_scenario_matrix.json').read_text());cls.b=json.loads((C/'CHECKS/boundary_correctness.json').read_text());cls.c=json.loads((C/'RESULTS/m4_cost_model.json').read_text());cls.p=json.loads((C/'RESULTS/gated_plan_32k_v3.json').read_text());cls.r=json.loads((C/'CHECKS/reuse_sample_count.json').read_text())
 def test_scenarios(self):
  self.assertEqual(self.s['safe_scenarios'],['A','B','C','G']);self.assertEqual(self.s['unsafe_scenarios'],['D','E','F','H'])
 def test_overlap(self):self.assertEqual(self.c['overlap_status'],'OVERLAP_UNSAFE')
 def test_boundary(self):
  self.assertFalse(self.b['results']['8192']['match']);self.assertTrue(self.b['results']['16384']['match']);self.assertTrue(self.b['results']['32768']['match'])
 def test_reuse(self):self.assertTrue(self.r['ok'])
 def test_gate(self):
  self.assertEqual(self.p['status'],'NOOP');self.assertEqual(self.p['summary']['accepted_action_count'],0);self.assertEqual(self.p['summary']['K_used'],0)
 def test_final(self):self.assertEqual(self.c['final_decision'],'NOOP_AFTER_RECALIBRATION')
if __name__=='__main__':unittest.main()
