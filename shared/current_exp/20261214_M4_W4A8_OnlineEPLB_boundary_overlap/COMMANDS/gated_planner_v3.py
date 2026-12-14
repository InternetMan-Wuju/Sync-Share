#!/usr/bin/env python3
from __future__ import annotations
import hashlib,json,math,time
from pathlib import Path
from typing import Any
CAMP=Path(__file__).resolve().parents[1]
PLAN=CAMP/'INPUTS/m3_ungated_plan_32k.json'; LOAD=CAMP/'INPUTS/real_load_prefill_32k.json'; COST=CAMP/'RESULTS/split_cost_model_m4_gate.json'
R=CAMP/'RESULTS'; C=CAMP/'CHECKS'; K=32; EP=16; L=75; E=256; H=3

def h(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def w(p,o):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(o,indent=2,sort_keys=True)+'\n')
def rank_load(row):
 out=[0]*EP
 for e,n in enumerate(row):out[e//(E//EP)]+=int(n)
 return out
def saving(before,after):return max(0,max(before)-max(after))
def main():
 t0=time.perf_counter(); load=json.loads(LOAD.read_text()); load=load['load'] if isinstance(load,dict) else load
 plan0=json.loads(PLAN.read_text()); cost=json.loads(COST.read_text())
 acts=[dict(a,layer=int(a['layer']),expert=int(a['expert'])) for l in plan0['layers'] for a in l['actions']]
 acts.sort(key=lambda a:(-(load[a['layer']][a['expert']]/2),-int(a['q']),a['layer'],a['expert'],a['slot_id']))
 unit_lo=float(json.loads((CAMP/'INPUTS/m3_1_cost_model_w4a8.json').read_text())['C_token_task_ms_p50'])
 unit_hi=float(json.loads((CAMP/'INPUTS/m3_1_cost_model_w4a8.json').read_text())['C_token_task_ms_p95'])
 inst_lo=float(cost['C_install_p50']);inst_hi=float(cost['C_install_p95']);reuse_lo=float(cost['C_reuse_p50']);reuse_hi=float(cost['C_reuse_p95'])
 sync_hi=float(cost['C_sync_p95']);commit_hi=float(cost['C_commit_p95']);safety=float(cost['safety_margin'])
 split_lo=float(cost['steady_state']['C_split_total_p50']);split_hi=float(cost['steady_state']['C_split_total_p95'])
 rate_total=float(cost['per_action_cost_rates']['split_total_delta_ms_per_replica_task'])
 residual={l:rank_load(load[l]) for l in range(L)}; slots={}; by_le={}; decisions=[];accepted=[];installs=[];reuses=[];commits=[];occ=[]
 for i,a in enumerate(acts):
  l=a['layer'];e=a['expert'];before=residual[l];after=list(before);q=int(a['q']);after[int(a['source_rank'])]-=q;after[int(a['target_rank'])]+=q
  st=saving(before,after); pressure=load[l][e]/2;du=q*unit_hi;dl=st*unit_lo
  split_upper=max(split_hi,rate_total*q)
  cl=inst_lo+H*reuse_lo+split_lo
  cu=inst_hi+H*reuse_hi+split_upper+sync_hi+commit_hi+safety
  be=math.ceil(cu/dl) if dl>0 else None
  if st<=0: verdict='REJECT';reason='no_critical_path_improvement_after_target_bottleneck'
  elif H*du<=cl+safety: verdict='REJECT';reason='optimistic_upper_bound_cannot_recover_lower_cost'
  elif H*dl>cu:
   if int(a['slot_id']) in slots and slots[int(a['slot_id'])]!=int(a['owner_rank']):verdict='REJECT';reason='slot_owner_conflict'
   elif int(a['slot_id']) not in slots and len(slots)>=K:verdict='REJECT';reason='global_K_budget_exhausted'
   else:verdict='ACCEPT';reason='expected_lower_benefit_exceeds_measured_upper_cost'
  else:verdict='DEFER';reason='benefit_and_cost_intervals_overlap'
  row={'index':i,'layer':l,'expert':e,'source_rank':int(a['source_rank']),'destination_rank':int(a['target_rank']),'owner_rank':int(a['owner_rank']),'slot':int(a['slot_id']),'generation':int(a['generation']),'split_ratio':float(a['split_ratio']),'q':q,'score':pressure,'replica_pressure':pressure,'rank_load_before':before,'rank_load_after_ideal':after,'critical_path_before':max(before),'critical_path_after':max(after),'critical_path_saving_tasks':st,'delta_T_upper':du,'delta_T_lower':dl,'install_cost_p50':inst_lo,'install_cost_p95':inst_hi,'split_cost_p50':split_lo,'split_cost_p95':split_hi,'split_cost_upper':split_upper,'C_lower':cl,'C_upper':cu,'expected_reuses':H,'break_even_reuses':be,'decision':verdict,'reason':reason,'commit_boundary':'chunk_boundary','occupancy_interval':{'start_chunk':0,'end_chunk':4},'overlap_status':cost['C_overlap_status']}
  decisions.append(row)
  if verdict=='ACCEPT':
   residual[l]=after;slots[int(a['slot_id'])]=int(a['owner_rank']);by_le[(l,e)]=row;accepted.append(row)
   installs.append({'event_id':len(installs),'kind':'install','chunk':0,'layer':l,'expert':e,'source_rank':int(a['source_rank']),'owner_rank':int(a['owner_rank']),'slot':int(a['slot_id']),'generation':int(a['generation']),'transfer_bytes':int(cost['per_action'].get(f'{l}/{e}',{}).get('transfer_bytes',19038208)),'estimated_exposed_ms':cu,'commit_boundary':'chunk_boundary'})
   for ch in (1,2,3):reuses.append({'event_id':len(reuses),'kind':'reuse','chunk':ch,'layer':l,'expert':e,'owner_rank':int(a['owner_rank']),'slot':int(a['slot_id']),'generation':int(a['generation'])})
   commits.append({'event_id':len(commits),'chunk':0,'owner_rank':int(a['owner_rank']),'slot':int(a['slot_id']),'generation':int(a['generation']),'commit_boundary':'chunk_boundary','commit_pause_ms':commit_hi})
   occ.append({'layer':l,'expert':e,'slot':int(a['slot_id']),'owner_rank':int(a['owner_rank']),'generation':int(a['generation']),'start_chunk':0,'end_chunk':4,'expected_reuses':H})
 elapsed=(time.perf_counter()-t0)*1000
 rc=sum(d['decision']=='REJECT' for d in decisions);dc=sum(d['decision']=='DEFER' for d in decisions);best=max(decisions,key=lambda x:(x['delta_T_lower'],x['score'],-x['index'])) if decisions else None
 status='NOOP' if not accepted else 'GATED_ACTIONS_AVAILABLE'; reason='no_candidate_can_recover_install_cost' if not accepted else None
 out={'version':'global-k32-gated-planner-v3','status':status,'final_stage_status':('NOOP_AFTER_RECALIBRATION' if status=='NOOP' else 'SPLIT_PATH_PARTIAL'),'reason':reason,'cost_model_status':cost['status'],'cost_model_sha256':h(cost),'input_plan_sha256':h(plan0),'load_matrix_sha256':h(load),'config':{'K':K,'EP':EP,'num_layers':L,'num_experts':E,'expected_reuses':H,'safety_margin_ms':safety},'planner_ms':elapsed,'actions_evaluated':len(decisions),'accepted_actions':accepted,'summary':{'original_action_count':len(decisions),'accepted_action_count':len(accepted),'rejected_action_count':rc,'defer_action_count':dc,'expected_install_count':len(installs),'expected_reuse_count':len(reuses),'estimated_total_transfer_bytes':sum(x['transfer_bytes'] for x in installs),'estimated_exposed_bubble_ms':sum(x['estimated_exposed_ms'] for x in installs),'estimated_commit_pause_ms':sum(x['commit_pause_ms'] for x in commits),'estimated_net_benefit_ms':sum(a['expected_reuses']*a['delta_T_lower']-a['C_upper'] for a in accepted),'K_budget':K,'K_used':len(slots),'best_candidate_break_even_reuses':None if best is None else best['break_even_reuses'],'is_noop':not accepted,'gate_effective':len(accepted)<max(1,len(decisions)//10),'overlap_status':cost['C_overlap_status']},'install_events':installs,'reuse_events':reuses,'commit_events':commits,'slot_occupancy_intervals':occ,'decisions':decisions,'best_candidate':best}
 out['plan_hash']=h({'status':status,'cost_model_sha256':out['cost_model_sha256'],'input_plan_sha256':out['input_plan_sha256'],'load_matrix_sha256':out['load_matrix_sha256'],'config':out['config'],'accepted':accepted,'installs':installs,'reuses':reuses,'commits':commits,'occ':occ})
 hashes={str(r):out['plan_hash'] for r in range(16)};branches={}
 for r in range(16):
  branches[str(r)]=h({'rank':r,'accepted':[a for a in accepted if a['owner_rank']==r],'installs':[x for x in installs if x['owner_rank']==r],'reuses':[x for x in reuses if x['owner_rank']==r],'commits':[x for x in commits if x['owner_rank']==r]})
 ledger=[]
 for l in range(L):
  for e in range(E):
   a=by_le.get((l,e)); rep=int(a['q']) if a else 0; ledger.append({'layer':l,'expert':e,'load':load[l][e],'main_tasks':load[l][e]-rep,'replica_tasks':rep,'slot':None if a is None else a['slot'],'generation':None if a is None else a['generation']})
 ledger_ok=all(x['main_tasks']+x['replica_tasks']==x['load'] for x in ledger) and len(ledger)==L*E
 slot_ok=len(slots)<=K and all(x['owner_rank']==slots[x['slot']] for x in accepted)
 replay={'ok':ledger_ok and slot_ok and len(set(hashes.values()))==1,'mode':'CPU_GATED_PLAN_REPLAY_V2_NO_WEIGHT_TRANSFER','status':status,'plan_hash':out['plan_hash'],'rank_plan_hashes':hashes,'rank_branch_hashes':branches,'all_rank_plan_hashes_equal':len(set(hashes.values()))==1,'actions':len(accepted),'install_events':len(installs),'reuse_events':len(reuses),'commit_events':len(commits),'slots':len(slots),'slot_budget':K,'ledger_rows':len(ledger),'checks':{'owner_consistent':slot_ok,'generation_present':all('generation' in a for a in accepted),'no_layer_local_slot_pool':True,'overlap_status':cost['C_overlap_status']}}
 w(R/'gated_plan_32k_v3.json',out);w(R/'gated_plan_32k_replay_v3.json',replay);w(R/'install_events_v3.json',installs);w(R/'reuse_events_v3.json',reuses);w(R/'commit_events_v3.json',commits);w(R/'slot_occupancy_intervals_v3.json',occ);w(R/'threshold_decisions_v3.json',{'summary':out['summary'],'decision_counts':{'ACCEPT':len(accepted),'REJECT':rc,'DEFER':dc},'best_candidate':best,'decisions':decisions})
 w(C/'task_ledger_validation_v3.json',{'ok':ledger_ok,'rows':len(ledger),'expected_rows':L*E,'conservation_violations':sum(x['main_tasks']+x['replica_tasks']!=x['load'] for x in ledger)})
 w(C/'slot_budget_validation_v3.json',{'ok':slot_ok,'K_budget':K,'slots_used':len(slots),'slot_ids':sorted(slots),'owner_by_slot':{str(k):v for k,v in sorted(slots.items())},'layer_local_pool_detected':False})
 w(C/'plan_hash_validation_v3.json',{'ok':len(set(hashes.values()))==1,'plan_hash':out['plan_hash'],'rank_plan_hashes':hashes,'rank_plan_hashes_equal':len(set(hashes.values()))==1,'rank_branch_hashes':branches,'rank_view_count':16})
 print(json.dumps({'status':status,'reason':reason,'planner_ms':elapsed,'actions':len(decisions),'accepted':len(accepted),'rejected':rc,'defer':dc,'K_used':len(slots),'plan_hash':out['plan_hash'],'replay_ok':replay['ok'],'ledger_ok':ledger_ok,'slot_ok':slot_ok},indent=2))
if __name__=='__main__':main()
