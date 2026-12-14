"""M4 overlap isolation scenarios built on the M3.2 single-dispatch path."""
from __future__ import annotations
import json,time
from pathlib import Path
from typing import Optional
import torch
import torch.distributed as dist
import m32_reference as ref

_STATE={"cfg":None,"patched":False,"rank":None,"request_id":None,"phase":None,"prepared":{},"shadow":{},"migration_group":None,"scenario":None,"qpositive":False,"acted":False,"map_version":1,"proxy_cache":{},"persistent_send":{},"persistent_shadow":{},"shadow_index":{},"commit_generation":0}
FIELDS=ref._FIELDS

def _log(row):
 c=Path(_STATE['cfg']['log_dir']);c.mkdir(parents=True,exist_ok=True);row.update(rank=ref._rank(),request_id=_STATE['request_id'],phase=_STATE['phase'],scenario=_STATE['scenario'],qpositive=_STATE['qpositive'],timestamp=time.time());
 with (c/f"rank{ref._rank()}.jsonl").open('a') as f:f.write(json.dumps(row,separators=(',',':'))+'\n')

def _tensor_desc(t):
 return {'dtype':str(t.dtype),'shape':list(t.shape),'stride':list(t.stride()),'layout':str(t.layout),'device':str(t.device),'nbytes':int(t.numel()*t.element_size())}

def _action():
 return dict(_STATE['cfg']['actions'][0])

def _prepare_shadow(experts):
 a=_action();rank=ref._rank();src=int(a['source_rank']);owner=int(a['owner_rank']);slot=int(a['slot_id'])
 prep_start=time.perf_counter();send=None;shadow=None
 if rank==src:
  send=_STATE['persistent_send'].get(slot)
  if send is None:
   send={n:torch.empty_like(t) for n,t in ref._state_slices(experts,int(a['expert'])%int(_STATE['cfg']['main_per_rank'])).items()};_STATE['persistent_send'][slot]=send
  for n,t in ref._state_slices(experts,int(a['expert'])%int(_STATE['cfg']['main_per_rank'])).items():send[n].copy_(t)
 elif rank==owner:
  bufs=_STATE['persistent_shadow'].get(slot)
  if bufs is None:
   bufs=[{n:torch.empty_like(t) for n,t in ref._state_slices(experts,0).items()} for _ in range(2)];_STATE['persistent_shadow'][slot]=bufs
  idx=_STATE['shadow_index'].get(slot,0);shadow=bufs[idx];_STATE['shadow_index'][slot]=1-idx
 _STATE['shadow'][slot]=shadow
 _STATE['commit_generation']+=1
 gen=int(_STATE['commit_generation'])
 prep={'send':send,'shadow':shadow,'source_rank':src,'owner_rank':owner,'slot':slot,'generation':gen,'prep_s':time.perf_counter()-prep_start,'prepared_at':time.time(),'persistent_send':send is not None,'persistent_shadow':shadow is not None}
 _STATE['prepared'][slot]=prep
 _log({'kind':'scenario_prepare','slot':slot,'source_rank':src,'owner_rank':owner,'prepare_s':prep['prep_s'],'send_fields':None if send is None else {k:_tensor_desc(v) for k,v in send.items()}})
 return prep

def _post_migration(prep,stream=None,group=None,label=''):
 rank=ref._rank();ops=[]
 with torch.npu.stream(stream) if stream is not None else _null():
  if rank==prep['source_rank']:
   for n in FIELDS:
    ops.append(dist.P2POp(dist.isend,prep['send'][n],prep['owner_rank'],group))
  elif rank==prep['owner_rank']:
   for n in FIELDS:
    ops.append(dist.P2POp(dist.irecv,prep['shadow'][n],prep['source_rank'],group))
  t0=time.perf_counter()
  reqs=dist.batch_isend_irecv(ops) if ops else []
 post_s=time.perf_counter()-t0
 ev=None
 try:
  ev=torch.npu.Event(enable_timing=True);ev.record(stream) if stream is not None else ev.record()
 except Exception: pass
 ctx={**prep,'ops':len(ops),'reqs':reqs,'stream':stream,'group':group,'post_s':post_s,'start':t0,'event':ev,'label':label}
 _log({'kind':'scenario_migration_post','slot':prep['slot'],'ops':len(ops),'post_s':post_s,'stream':str(stream) if stream is not None else str(torch.npu.current_stream()),'group':str(group),'label':label,'wait':'pending'})
 return ctx

def _wait_migration(ctx):
 t0=time.perf_counter()
 for r in ctx.get('reqs',[]):r.wait()
 if ctx.get('stream') is not None:ctx['stream'].synchronize()
 else:torch.npu.synchronize()
 transfer_wait_s=time.perf_counter()-t0
 c0=time.perf_counter()
 if ref._rank()==ctx['owner_rank']:
  active=ref._STATE['slots'][ctx['slot']];active['tensors']=ctx['shadow'];active['generation']=ctx['generation'];active['ready']=True;active['map_version']+=1;_STATE['map_version']+=1
 dist.barrier();torch.npu.synchronize();commit_s=time.perf_counter()-c0
 _log({'kind':'scenario_migration_wait','slot':ctx['slot'],'transfer_wait_s':transfer_wait_s,'commit_s':commit_s,'wait_s':transfer_wait_s+commit_s,'stream':str(ctx['stream']) if ctx['stream'] is not None else str(torch.npu.current_stream()),'group':str(ctx['group']),'generation':ctx['generation'],'label':ctx['label']})
 return transfer_wait_s+commit_s

class _null:
 def __enter__(self):return self
 def __exit__(self,*a):return False

def _migration_group():
 if _STATE['cfg'].get('use_new_group',False):
  if _STATE['migration_group'] is None:
   try:_STATE['migration_group']=dist.new_group(ranks=list(range(int(_STATE['cfg']['ep']))),backend='hccl')
   except Exception as e:_log({'kind':'new_group_error','error':repr(e)});raise
  return _STATE['migration_group']
 return None

def _topk_for_q(layer,topk,qpositive):
 if not qpositive:return topk,None,None
 st,matched,local_q,replica_comm=ref._split_topk(topk,_action())
 return st,matched,local_q

def _baseline_or_split(layer,hidden,topk,qpositive,orig):
 if qpositive:
  out,detail=ref._split_forward(layer,hidden,topk,_action())
  if out is not None:return out,detail
 return ref._baseline_forward(layer,hidden,topk,orig),None

def _dispatch_only(layer,hidden,topk,qpositive):
 st,matched,q=_topk_for_q(layer,topk,qpositive)
 ref._set_dispatch_expert_width(layer,int(_STATE['cfg']['num_experts']) if qpositive else int(_STATE['cfg']['main_per_rank'])*int(_STATE['cfg']['ep']))
 t0=time.perf_counter();dout=layer.dispatcher.dispatch(hidden_states=hidden,topk_output=st);torch.npu.synchronize();dt=time.perf_counter()-t0
 return dout,dt,matched,q,st

def _unified_split_after_dispatch(layer,dout,a):
 from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPNormalCombineInput
 if ref._rank()!=int(a['owner_rank']):
  return _split_after_dispatch(layer,dout,a)
 slot=ref._STATE['slots'][int(a['slot_id'])];gen=int(slot['generation']);ptr=int(slot['tensors']['w13_weight'].data_ptr());key=(int(a['slot_id']),gen,ptr)
 proxy=_STATE['proxy_cache'].get(key)
 if proxy is None:
  proxy={}
  for name in FIELDS:
   m=getattr(layer,name,None);q=slot['tensors'].get(name)
   if m is not None and q is not None:proxy[name]=torch.cat([m,q],dim=0).contiguous()
  _STATE['proxy_cache']={key:proxy}
  _log({'kind':'unified_proxy_build','slot':a['slot_id'],'generation':gen,'ptr':ptr,'fields':{k:_tensor_desc(v) for k,v in proxy.items()}})
 ci=layer.quant_method.runner.run(dout,ref._quant_info_from_state(proxy));out=layer.dispatcher.combine(combine_input=ci)
 if getattr(layer,'reduce_results',False) and (int(getattr(layer,'moe_tp_size',1))>1 or int(getattr(layer,'moe_ep_size',1))>1):
  from sglang.srt.distributed import tensor_model_parallel_all_reduce
  out=tensor_model_parallel_all_reduce(out)
 torch.npu.synchronize();return out.contiguous()

def _split_after_dispatch(layer,dout,a):
 from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPNormalCombineInput,DeepEPNormalDispatchOutput
 counts=[int(x) for x in dout.num_recv_tokens_per_expert];assert len(counts)==17
 mc=sum(counts[:-1]);rc=counts[-1];recv=dout.hidden_states;scale=dout.hidden_states_scale
 mh=recv[:mc].clone();rh=recv[mc:mc+rc].clone();ms=None if scale is None else scale[:mc].clone();rs=None if scale is None else scale[mc:mc+rc].clone()
 if rc:
  slot=ref._STATE['slots'][int(a['slot_id'])];assert slot['ready'] and ref._rank()==int(a['owner_rank'])
  rd=DeepEPNormalDispatchOutput(rh,rs,dout.topk_ids[mc:mc+rc],dout.topk_weights[mc:mc+rc],[rc])
  rci=layer.quant_method.runner.run(rd,ref._quant_info_from_state(slot['tensors']));torch.npu.synchronize();ro=rci.hidden_states.clone()
 else:ro=rh
 if mc:
  md=DeepEPNormalDispatchOutput(mh,ms,dout.topk_ids[:mc],dout.topk_weights[:mc],counts[:-1]);mci=layer.quant_method.runner.run(md,ref._quant_info_from_layer(layer));torch.npu.synchronize();mo=mci.hidden_states.clone()
 else:mo=mh
 dist.barrier();out_hs=torch.cat([mo,ro],dim=0) if mc and rc else (mo if mc else ro)
 out=layer.dispatcher.combine(combine_input=DeepEPNormalCombineInput(out_hs,dout.topk_ids,dout.topk_weights))
 if getattr(layer,'reduce_results',False) and (int(getattr(layer,'moe_tp_size',1))>1 or int(getattr(layer,'moe_ep_size',1))>1):
  from sglang.srt.distributed import tensor_model_parallel_all_reduce
  out=tensor_model_parallel_all_reduce(out)
 torch.npu.synchronize();return out.contiguous()

def _core_and_combine(layer,dout,qpositive):
 if qpositive:return _split_after_dispatch(layer,dout,_action())
 ci=layer.quant_method.runner.run(dout,ref._quant_info_from_layer(layer));out=layer.dispatcher.combine(combine_input=ci)
 if getattr(layer,'reduce_results',False) and (int(getattr(layer,'moe_tp_size',1))>1 or int(getattr(layer,'moe_ep_size',1))>1):
  from sglang.srt.distributed import tensor_model_parallel_all_reduce
  out=tensor_model_parallel_all_reduce(out)
 torch.npu.synchronize();return out.contiguous()

def _m4_forward(self,hidden,topk,orig):
 cfg=_STATE['cfg']
 if not cfg or not cfg.get('enabled',True):return orig(self,hidden,topk)
 if ref._STATE['cfg'] is None:ref._init_runtime(cfg)
 marker=ref._marker(Path(cfg.get('marker','/exp-logs/active_request.json')));phase=str(marker.get('phase',''));rid=str(marker.get('request_id',''))
 if rid!=_STATE['request_id']:
  _STATE['request_id']=rid;_STATE['acted']=False
 _STATE['phase']=phase
 if phase=='setup_install':
  if not ref._STATE['installed']:ref._install_slots_once(self)
  return ref._baseline_forward(self,hidden,topk,orig)
 if phase in {'reuse_microbench','reinstall_microbench'} and int(self.layer_id)==int(_action()['model_layer']) and not _STATE['acted']:
  _STATE['acted']=True
  if not ref._STATE['installed']:ref._install_slots_once(self)
  a=_action();slot=int(a['slot_id']);torch.npu.synchronize()
  owner=ref._rank()==int(a['owner_rank'])
  for horizon in [1,2,4,8,16,32] if phase=='reuse_microbench' else [1,2,4,8]:
   for sample in range(30):
    if phase=='reinstall_microbench':
     p=_prepare_shadow(self);c=_post_migration(p,None,None,f'reinstall_h{horizon}');_wait_migration(c)
    t0=time.perf_counter()
    if owner:
     for _ in range(horizon):
      st=ref._STATE['slots'][slot];ok=st['ready'] and st['owner_rank']==int(a['owner_rank']) and st['generation']>=int(a['generation'])
    torch.npu.synchronize() if owner else None
    reuse_s=time.perf_counter()-t0
    _log({'kind':'reuse_horizon','horizon':horizon,'sample':sample,'owner':owner,'reuse_s':reuse_s,'slot':slot,'generation':ref._STATE['slots'][slot]['generation'] if owner else int(a['generation']),'mode':phase})
  return ref._baseline_forward(self,hidden,topk,orig)
 if not phase.startswith('scenario_'):return ref._baseline_forward(self,hidden,topk,orig)
 parts=phase.split('_');scenario=parts[1];qpos=parts[-1]=='qpositive'
 _STATE['scenario']=scenario;_STATE['qpositive']=qpos
 # Scenario B deliberately performs migration after the last MoE, so no DeepEP is in flight.
 if scenario=='B' and int(self.layer_id)!=77:return ref._baseline_forward(self,hidden,topk,orig)
 if scenario!='B' and int(self.layer_id)!=int(_action()['model_layer']):return ref._baseline_forward(self,hidden,topk,orig)
 if _STATE['acted']:return ref._baseline_forward(self,hidden,topk,orig)
 _STATE['acted']=True
 a=_action();slot=int(a['slot_id'])
 if scenario=='A':return _baseline_or_split(self,hidden,topk,qpos,orig)[0]
 if scenario=='B':
  out=ref._baseline_forward(self,hidden,topk,orig)
  p=_prepare_shadow(self);c=_post_migration(p,None,None,'B_after_foreground');_wait_migration(c);return out
 if scenario=='C':
  p=_prepare_shadow(self);c=_post_migration(p,None,None,'C_before_foreground');_wait_migration(c)
  if not qpos:return ref._baseline_forward(self,hidden,topk,orig)
  st,matched,q=_topk_for_q(self,topk,True);ref._set_dispatch_expert_width(self,int(_STATE['cfg']['num_experts']));dout=self.dispatcher.dispatch(hidden_states=hidden,topk_output=st);return _unified_split_after_dispatch(self,dout,_action())
 if scenario=='D':
  p=_prepare_shadow(self);c=_post_migration(p,torch.npu.Stream(),_migration_group(),'D_dispatch_only')
  dout,dt,matched,q,st=_dispatch_only(self,hidden,topk,qpos);_wait_migration(c);out=_core_and_combine(self,dout,qpos)
  _log({'kind':'scenario_D','dispatch_s':dt,'matched':matched,'local_q':q});return out
 if scenario=='E':
  dout,dt,matched,q,st=_dispatch_only(self,hidden,topk,qpos)
  p=_prepare_shadow(self);c=_post_migration(p,torch.npu.Stream(),_migration_group(),'E_combine_only')
  tc=time.perf_counter();out=_core_and_combine(self,dout,qpos);combine_s=time.perf_counter()-tc;_wait_migration(c)
  _log({'kind':'scenario_E','dispatch_s':dt,'combine_s':combine_s,'matched':matched,'local_q':q});return out
 if scenario in {'F','G','H'}:
  if scenario=='G':
   p=_prepare_shadow(self);c=_post_migration(p,None,None,'G_same_stream_default_group')
  elif scenario=='H':
   p=_prepare_shadow(self);c=_post_migration(p,torch.npu.Stream(),_migration_group(),'H_diff_stream_diff_group')
  else:
   p=_prepare_shadow(self);c=_post_migration(p,torch.npu.Stream(),_migration_group(),'F_diff_stream_diff_group')
  out=_baseline_or_split(self,hidden,topk,qpos,orig)[0];_wait_migration(c);return out
 return ref._baseline_forward(self,hidden,topk,orig)

def make_hook(config):
 cfg=json.loads(Path(config['config_json']).read_text());_STATE['cfg']=cfg
 from sglang.srt.layers.moe.ep_moe.layer import DeepEPMoE
 if not _STATE['patched']:
  _STATE['patched']=True;orig=DeepEPMoE.forward
  def forward(self,hidden_states,topk_output):return _m4_forward(self,hidden_states,topk_output,orig)
  DeepEPMoE.forward=forward
 def noop(module,args,output):return None
 return noop
