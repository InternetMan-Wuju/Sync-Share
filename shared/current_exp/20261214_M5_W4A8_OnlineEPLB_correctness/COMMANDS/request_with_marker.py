#!/usr/bin/env python3
import argparse, hashlib, json, time, urllib.request
from datetime import datetime, timezone
from pathlib import Path
ap=argparse.ArgumentParser()
ap.add_argument('--url', default='http://127.0.0.1:18023')
ap.add_argument('--input', type=Path, required=True)
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--phase', required=True)
ap.add_argument('--request-id', required=True)
ap.add_argument('--marker', type=Path, default=Path('/home/chengyetai/workspace/current_exp/20261214_050931_M3_W4A8_load_globalK32/LOGS/collection_m3_load_capture/active_request.json'))
ap.add_argument('--max-new-tokens', type=int, default=2)
a=ap.parse_args(); d=json.loads(a.input.read_text()); ids=d['input_ids']
marker={'phase':a.phase,'request_id':a.request_id,'input_trace_hash':d.get('input_sha256'),'input_tokens':len(ids),'started_at':datetime.now(timezone.utc).astimezone().isoformat(timespec='milliseconds')}
a.marker.parent.mkdir(parents=True, exist_ok=True); a.marker.write_text(json.dumps(marker,ensure_ascii=False,indent=2)+'\n')
payload={'input_ids':ids,'sampling_params':{'max_new_tokens':a.max_new_tokens,'temperature':0,'ignore_eos':True},'stream':True}
req=urllib.request.Request(a.url+'/generate',data=json.dumps(payload,separators=(',',':')).encode(),headers={'Content-Type':'application/json'},method='POST')
t0=time.perf_counter(); first=None; out_ids=[]; text=''; meta=None; events=0; error=None
try:
 with urllib.request.urlopen(req,timeout=1800) as r:
  for raw in r:
   if not raw.startswith(b'data:'): continue
   body=raw[5:].strip()
   if body==b'[DONE]': break
   o=json.loads(body); events+=1; meta=o.get('meta_info') or meta
   x=o.get('output_ids') or []
   if x:
    if first is None: first=time.perf_counter()
    out_ids.extend(x)
   if o.get('text'): text=o['text']
except Exception as exc: error=f'{type(exc).__name__}: {exc}'
end=time.perf_counter()
rec={'phase':a.phase,'request_id':a.request_id,'input_file':str(a.input),'input_tokens':len(ids),'input_trace_hash':d.get('input_sha256'),'started_at':marker['started_at'],'finished_at':datetime.now(timezone.utc).astimezone().isoformat(timespec='milliseconds'),'ttft_s':None if first is None else first-t0,'total_s':end-t0,'output_ids':out_ids,'output_ids_sha256':hashlib.sha256(json.dumps(out_ids,separators=(',',':')).encode()).hexdigest(),'text':text,'events':events,'meta_info':meta,'error':error}
a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n')
try: a.marker.unlink()
except FileNotFoundError: pass
print(json.dumps({k:rec[k] for k in ('phase','request_id','input_tokens','ttft_s','total_s','output_ids_sha256','error')},indent=2))
if error: raise SystemExit(1)
