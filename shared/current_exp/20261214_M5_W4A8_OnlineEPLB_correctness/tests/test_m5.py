import json,unittest
from pathlib import Path
C=Path(__file__).resolve().parents[1]
class T(unittest.TestCase):
 def test_blocker(self):
  s=json.loads((C/'RESULTS/STAGE_STATUS.json').read_text());self.assertEqual(s['final_decision'],'M5_8K_CORRECTNESS_BLOCKER');self.assertFalse(s['phase2_executed'])
 def test_pairs(self):
  r=json.loads((C/'CHECKS/m5_8k_repro.json').read_text());self.assertEqual(r['mismatch_count']+r['match_count'],10);self.assertEqual(r['mismatch_count'],5);self.assertTrue(r['first_two_tokens_stable'])
 def test_no_perf(self):
  p=json.loads((C/'RESULTS/M5_PERFORMANCE_AB.json').read_text());self.assertEqual(p['status'],'NOT_EXECUTED')
 def test_cost_not_validated(self):
  c=json.loads((C/'RESULTS/M5_BOUNDARY_PREFETCH_COST_MODEL.json').read_text());self.assertFalse(c['correctness_validated'])
if __name__=='__main__':unittest.main()
