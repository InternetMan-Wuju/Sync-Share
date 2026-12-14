#!/usr/bin/env python3
from __future__ import annotations
import glob,json,math,statistics
from pathlib import Path
CAMP=Path(__file__).resolve().parents[1]

def st(xs):
 xs=sorted(float(x) for x in xs);i=max(0,math.ceil(.95*len(xs))-1);return {'n':len(xs),'p50':statistics.median(xs),'p95':xs[i],'max':xs[-1]}

def main():
 bdir=glob.glob(str(CAMP/'LOGS/boundary_*/m4'))[0];rows=[]
 for p in glob.glob(bdir+'/rank*.jsonl'):
  for l in open(p):rows.append(json.loads(l))
 bsample=[x for x in rows if x.get('kind')=='scenario_migration_wait' and str(x.get('request_id','')).startswith('boundary_sample_')]
 prep=[x for x in rows if x.get('kind')=='scenario_prepare' and str(x.get('request_id','')).startswith('boundary_sample_')]
 metrics={}
 for name,rr in [('source',8),('owner',10)]:
  ss=[x for x in bsample if x.get('rank')==rr];pp=[x for x in prep if x.get('rank')==rr]
  metrics[name]={'prepare':st([x['prepare_s'] for x in pp]),'transfer_wait':st([x['transfer_wait_s'] for x in ss]),'commit':st([x['commit_s'] for x in ss]),'total_wait':st([x['wait_s'] for x in ss])}
 # 30-sample reuse horizons, owner rank10.
 reuse=[x for x in rows if x.get('kind')=='reuse_horizon' and x.get('owner') and x.get('rank')==10]
 horizons={}
 for mode in ['reuse_microbench','reinstall_microbench']:
  horizons[mode]={}
  for h in [1,2,4,8,16,32]:
   vals=[x['reuse_s'] for x in reuse if x['mode']==mode and x['horizon']==h]
   if vals:horizons[mode][str(h)]=st(vals)
 reinstall_wait=[x for x in rows if x.get('kind')=='scenario_migration_wait' and x.get('rank')==10 and x.get('request_id')=='reinstall_microbench']
 reinstall={'wait':st([x['wait_s'] for x in reinstall_wait]),'transfer_wait':st([x['transfer_wait_s'] for x in reinstall_wait]),'commit':st([x['commit_s'] for x in reinstall_wait])}
 status={}
 for p in glob.glob(str(CAMP/'RESULTS/scenarios/*.status')):
  name=Path(p).stem; txt=Path(p).read_text().split('\nNPU_CLEAN_LINES=')[0]; status[name]=json.loads(txt)
 out={'boundary':{'path':'chunk_or_request_boundary_sync','metrics':metrics,'samples_per_group':30},'reuse_reinstall':{'horizons':horizons,'reinstall_wait':reinstall},'scenarios':status}
 (CAMP/'RESULTS/boundary_commit_raw.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
 # Cost model combines M3.2 split costs with M4 boundary costs.
 split=json.loads((CAMP/'INPUTS/split_cost_model_w4a8.json').read_text());m31=json.loads((CAMP/'INPUTS/m3_1_cost_model_w4a8.json').read_text())
 owner=metrics['owner'];source=metrics['source']
 warm_p50=owner['total_wait']['p50'];warm_p95=max(owner['total_wait']['p95'],source['total_wait']['p95'])
 cold_p95=float(m31['C_install_p95'])
 reuse_p95=max(v['p95'] for v in horizons['reuse_microbench'].values())
 model={'version':'w4a8-m4-boundary-commit-cost-v1','status':'NOOP_AFTER_RECALIBRATION','final_decision':'NOOP_AFTER_RECALIBRATION','overlap_status':'OVERLAP_UNSAFE','cold':{'install_p95_ms':cold_p95,'note':'M3.1 first-use HCCL/cache cold outlier'},'warm':{'prepare_p95_ms':max(owner['prepare']['p95'],source['prepare']['p95']),'transfer_wait_p95_ms':max(owner['transfer_wait']['p95'],source['transfer_wait']['p95']),'commit_p95_ms':max(owner['commit']['p95'],source['commit']['p95']),'boundary_total_p50_ms':warm_p50,'boundary_total_p95_ms':warm_p95},'conservative':{'install_p95_ms':cold_p95,'reuse_p95_ms':reuse_p95,'dispatch_delta_p95_ms':split['steady_state']['C_dispatch_delta_p95'],'core_delta_p95_ms':split['steady_state']['C_core_delta_p95'],'combine_delta_p95_ms':split['steady_state']['C_combine_delta_p95'],'split_total_p95_ms':split['steady_state']['C_split_total_p95'],'sync_p95_ms':m31['C_sync_p95'],'commit_p95_ms':m31['C_commit_p95'],'safety_margin_ms':1.0},'reuse_horizons':horizons,'reinstall':reinstall,'evidence':{'boundary_samples':str(CAMP/'RESULTS/boundary_commit_raw.json')}}
 (CAMP/'RESULTS/m4_cost_model.json').write_text(json.dumps(model,indent=2,sort_keys=True)+'\n')
 # correctness summary
 b=CAMP/'RESULTS/boundary'; corr={}
 for size in [8192,16384,32768]:
  q=json.loads((b/f'q0_{size}.json').read_text());s=json.loads((b/f'boundary_{size}.json').read_text());corr[str(size)]={'q0':q['output_ids_sha256'],'boundary':s['output_ids_sha256'],'match':q['output_ids_sha256']==s['output_ids_sha256'],'q0_ttft_s':q['ttft_s'],'boundary_ttft_s':s['ttft_s']}
 (CAMP/'CHECKS/boundary_correctness.json').write_text(json.dumps({'ok':all(x['match'] for x in corr.values()),'results':corr,'note':'M4 single-action 3/4 boundary prototype; 8K mismatch is a blocking correctness result'},indent=2,sort_keys=True)+'\n')
 # scenario matrix
 safe={'A','B','C','G'};matrix={}
 for s in 'ABCDEFGH':
  matrix[s]={}
  for q in ['q0','qpositive']:
   key=f'{s}_{q}';x=status.get(key,{'valid':False,'scenario_rc':None});matrix[s][q]=x
 (CAMP/'RESULTS/overlap_scenario_matrix.json').write_text(json.dumps({'safe_scenarios':sorted(safe),'unsafe_scenarios':sorted(set('ABCDEFGH')-safe),'matrix':matrix,'first_error':'Invalid attr=601 / aclnnCamMoeCombineNormal / vector-core / HCCL watchdog in M3.2 and M4 concurrent cases'},indent=2,sort_keys=True)+'\n')
 (CAMP/'CHECKS/reuse_sample_count.json').write_text(json.dumps({'ok':all(v['n']>=30 for mode in horizons.values() for v in mode.values()),'horizons':horizons},indent=2,sort_keys=True)+'\n')
 print(json.dumps({'boundary':metrics,'reinstall':reinstall,'horizons':horizons,'correctness':corr},indent=2))
if __name__=='__main__':main()
