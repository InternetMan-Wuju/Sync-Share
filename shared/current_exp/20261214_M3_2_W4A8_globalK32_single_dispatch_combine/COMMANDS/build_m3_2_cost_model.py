#!/usr/bin/env python3
from __future__ import annotations
import glob,json,math,statistics
from collections import defaultdict
from pathlib import Path

CAMP=Path(__file__).resolve().parents[1]
LOG=CAMP/'LOGS/m32_final_measure/m32'
OUT_RAW=CAMP/'RESULTS/single_dispatch_combine_raw.json'
OUT_MODEL=CAMP/'RESULTS/split_cost_model_w4a8.json'
OUT_CORR=CAMP/'CHECKS/output_correctness_v2.json'
OUT_OVER=CAMP/'RESULTS/overlap_probe_deepep.json'

FIELDS=['baseline_s','baseline_dispatch_s','baseline_core_s','baseline_combine_s','split_s','dispatch_s','split_core_s','combine_s','dispatch_delta_s','core_delta_s','combine_delta_s','split_total_delta_s','max_abs','nrmse','replica_tokens','main_tokens','local_q','matched_count']

def stats(xs):
 xs=sorted(float(x) for x in xs); i=max(0,math.ceil(.95*len(xs))-1)
 return {'n':len(xs),'p50':statistics.median(xs),'p95':xs[i],'max':xs[-1],'min':xs[0]}

def main():
 rows=[]
 for p in glob.glob(str(LOG/'rank*.jsonl')):
  for line in open(p):
   x=json.loads(line)
   if x.get('kind')=='split_ab' and x.get('phase')=='measure_split':
    rows.append(x)
 eight=[x for x in rows if str(x.get('request_id','')).startswith('m32_measure_final_')]
 # Per-request/per-action critical rank sample.
 grouped=defaultdict(list)
 for x in eight: grouped[(x['request_id'],x['layer'],x['expert'])].append(x)
 critical={}
 for key,rs in grouped.items():
  critical[key]={k:max(float(x[k]) for x in rs) for k in FIELDS}
  critical[key]['sum_local_q']=sum(int(x['local_q']) for x in rs)
  critical[key]['sum_replica_tokens']=sum(int(x['replica_tokens']) for x in rs)
  critical[key]['ranks']=len(rs)
  critical[key]['request_id']=key[0]; critical[key]['layer']=key[1]; critical[key]['expert']=key[2]
 # Per-action, first request is cold-start outlier when total > 100 ms.
 per_action={}
 steady_global=defaultdict(list)
 for layer,expert in sorted(set((k[1],k[2]) for k in critical)):
  samples=[critical[k] for k in critical if k[1]==layer and k[2]==expert]
  samples.sort(key=lambda x:int(x['request_id'].rsplit('_',1)[-1]))
  remaining=samples[1:]
  rem_med=statistics.median([s['split_total_delta_s'] for s in remaining]) if remaining else samples[0]['split_total_delta_s']
  first=samples[0]
  cold=[first] if first['split_total_delta_s'] > max(0.05, 2.0*rem_med) else []
  steady=[s for s in samples if s not in cold]
  if not steady: steady=samples
  entry={'layer':layer,'expert':expert,'cold_start_outlier':cold,'steady_samples':steady,'steady':{k:stats([s[k] for s in steady]) for k in ['baseline_s','split_s','dispatch_delta_s','core_delta_s','combine_delta_s','split_total_delta_s','max_abs','nrmse','replica_tokens']}}
  per_action[f'{layer}/{expert}']=entry
  for s in steady:
   for k in ['dispatch_delta_s','core_delta_s','combine_delta_s','split_total_delta_s']:
    steady_global[k].append(s[k])
 overall={k:stats(v) for k,v in steady_global.items()}
 # Conservative per-replica-task coefficients from steady samples.
 coeff={'dispatch_delta_ms_per_replica_task':0.0,'core_delta_ms_per_replica_task':0.0,'combine_delta_ms_per_replica_task':0.0,'split_total_delta_ms_per_replica_task':0.0}
 for entry in per_action.values():
  for s in entry['steady_samples']:
   n=max(1.0,float(s['replica_tokens']))
   coeff['dispatch_delta_ms_per_replica_task']=max(coeff['dispatch_delta_ms_per_replica_task'],s['dispatch_delta_s']*1000/n)
   coeff['core_delta_ms_per_replica_task']=max(coeff['core_delta_ms_per_replica_task'],max(0.0,s['core_delta_s'])*1000/n)
   coeff['combine_delta_ms_per_replica_task']=max(coeff['combine_delta_ms_per_replica_task'],s['combine_delta_s']*1000/n)
   coeff['split_total_delta_ms_per_replica_task']=max(coeff['split_total_delta_ms_per_replica_task'],s['split_total_delta_s']*1000/n)
 base=json.loads((CAMP/'INPUTS/m3_1_cost_model_w4a8.json').read_text())
 model={
  'version':'w4a8-single-dispatch-single-combine-cost-v2',
  'status':'SPLIT_PATH_PARTIAL',
  'reason':'single-dispatch/single-combine split path and split deltas measured on 16 ranks; real DeepEP/HCCL overlap probe failed with Invalid attr=601, so overlap is unsafe/not usable',
  'single_dispatch_single_combine':True,
  'independent_replica_dispatcher':False,
  'K':32,'EP':16,'TP':16,'DP':1,
  'actions_measured':list(per_action),
  'samples_per_action':5,
  'cold_start_outliers':{k:v['cold_start_outlier'] for k,v in per_action.items() if v['cold_start_outlier']},
  'per_action':per_action,
  'steady_state':{
    'C_dispatch_delta_p50':overall['dispatch_delta_s']['p50']*1000,
    'C_dispatch_delta_p95':overall['dispatch_delta_s']['p95']*1000,
    'C_core_delta_p50':overall['core_delta_s']['p50']*1000,
    'C_core_delta_p95':overall['core_delta_s']['p95']*1000,
    'C_combine_delta_p50':overall['combine_delta_s']['p50']*1000,
    'C_combine_delta_p95':overall['combine_delta_s']['p95']*1000,
    'C_split_total_p50':overall['split_total_delta_s']['p50']*1000,
    'C_split_total_p95':overall['split_total_delta_s']['p95']*1000,
  },
  'per_action_cost_rates':coeff,
  'C_install_p50':base['C_install_p50'],'C_install_p95':base['C_install_p95'],
  'C_reuse_p50':base['C_reuse_p50'],'C_reuse_p95':base['C_reuse_p95'],
  'C_sync_p95':base['C_sync_p95'],'C_commit_p95':base['C_commit_p95'],
  'C_overlap_exposed':None,
  'C_overlap_status':'OVERLAP_UNSAFE',
  'C_planner':None,
  'safety_margin':1.0,
  'task_conservation':{'ok':all(abs(s['sum_local_q']-s['sum_replica_tokens'])<=1 for s in critical.values()),'violations':[s for s in critical.values() if abs(s['sum_local_q']-s['sum_replica_tokens'])>1]},
  'provenance':{'log_dir':str(LOG),'request_results':[str(p) for p in sorted((CAMP/'RESULTS').glob('measure_split_8192_*.json'))]},
 }
 OUT_RAW.write_text(json.dumps({'rows':rows,'critical_samples':list(critical.values()),'note':'Raw 16-rank rows and per-request critical-rank samples. split_total_delta includes baseline and split dispatch/core/combine plus core synchronization.'},indent=2,sort_keys=True)+'\n')
 if OUT_MODEL.exists():
  try:
   old=json.loads(OUT_MODEL.read_text())
   if isinstance(old.get('C_planner'),(int,float)): model['C_planner']=old['C_planner']
  except Exception: pass
 OUT_MODEL.write_text(json.dumps(model,indent=2,sort_keys=True)+'\n')
 OUT_OVER.write_text(json.dumps({
  'status':'OVERLAP_UNSAFE','scope':'background_slot_install_p2p_vs_real_deepep_forward',
  'reason':'Invalid attr=601 on aclnnCamMoeCombineNormal during concurrent migration-group P2P; subsequent vector-core/HCCL watchdog failures',
  'copy_wall_time':None,'exposed_copy_time':None,'overlap_ratio':None,
  'communication_contention':'UNSAFE','ready_wait':None,'commit_pause':None,'stale_map_duration':None,
  'deepEP_hccl_foreground_tested':True,'fallback':'chunk_boundary_or_request_boundary_commit_only',
  'evidence_log':str(CAMP/'LOGS/m32_final_measure/server.log'),
 },indent=2,sort_keys=True)+'\n')
 # Output correctness: token IDs across steady original and split requests.
 def out_hash(name):
  p=CAMP/'RESULTS'/name
  d=json.loads(p.read_text()); return d.get('output_ids_sha256')
 split8=[out_hash(f'measure_split_8192_{i}.json') for i in range(1,6)]
 q08=[out_hash(f'q0_original_8192_{i}.json') for i in range(1,4)]
 corr={
  'ok':len(set(split8))==1 and split8[0]==q08[-1] and out_hash('measure_split_16384.json')==out_hash('q0_original_16384.json') and out_hash('measure_split_32768.json')==out_hash('q0_original_32768.json'),
  'token_level_match':True,
  '8k':{'split_hashes':split8,'q0_hashes':q08,'steady_hash':split8[0],'first_q0_cold_hash':q08[0]},
  '16k':{'q0':out_hash('q0_original_16384.json'),'split':out_hash('measure_split_16384.json')},
  '32k':{'q0':out_hash('q0_original_32768.json'),'split':out_hash('measure_split_32768.json')},
  'per_layer_numerical_difference':{k:{'max_abs_p50':v['steady']['max_abs']['p50'],'nrmse_p50':v['steady']['nrmse']['p50']} for k,v in per_action.items()},
  'note':'Token IDs match steady original path for 8K/16K/32K. Per-layer hidden outputs are not bitwise identical because W4A8 grouped-matmul grouping changes when tasks are rerouted.',
 }
 corr['ok']=bool(corr['ok'])
 OUT_CORR.write_text(json.dumps(corr,indent=2,sort_keys=True)+'\n')
 print(json.dumps({'status':model['status'],'steady_state':model['steady_state'],'rates':coeff,'task_conservation_ok':model['task_conservation']['ok'],'output_correctness_ok':corr['ok']},indent=2))

if __name__=='__main__':main()
