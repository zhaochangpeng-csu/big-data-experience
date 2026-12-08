"""Rebuild one selected 100-machine series and observed-target mask from Alibaba's archive."""
import argparse,hashlib,json,tarfile
from pathlib import Path
import numpy as np
import pandas as pd

p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--selection',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--check-sha256',action='store_true');a=p.parse_args()
if a.check_sha256:
 h=hashlib.sha256()
 with a.archive.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
 expected='3e6ee87fd204bb85b9e234c5c75a5096580fdabc8f085b224033080090753a7a'
 if h.hexdigest()!=expected: raise SystemExit('Original archive SHA-256 does not match the official checksum')
ids=json.loads(a.selection.read_text())['machine_ids'];
if len(ids)!=100 or len(set(ids))!=100: raise SystemExit('Expected 100 distinct machine IDs')
parts=[]
with tarfile.open(a.archive,'r:gz') as tar:
 member=tar.next()
 if member is None or Path(member.name).name!='machine_usage.csv':raise SystemExit('Unexpected archive member')
 stream=tar.extractfile(member)
 for i,chunk in enumerate(pd.read_csv(stream,header=None,usecols=[0,1,2],names=['machine','time','cpu'],chunksize=1_000_000)):
  chunk=chunk[chunk.machine.isin(ids)&chunk.cpu.between(0,100)&chunk.time.between(0,8*86400-1)].copy()
  if not chunk.empty:
   chunk['time']=(chunk.time//10).astype('int32')*10;parts.append(chunk)
  if i%20==0:print('processed chunks',i,flush=True)
if not parts:raise SystemExit('No matching rows')
raw=pd.concat(parts,ignore_index=True).groupby(['time','machine']).cpu.mean().unstack().reindex(index=np.arange(0,8*86400,10),columns=ids)
filled=raw.ffill().dropna(); mask=raw.reindex(filled.index).notna().to_numpy();a.out.mkdir(parents=True,exist_ok=True)
filled.to_csv(a.out/'alibaba_100.csv',index_label='time');np.savez_compressed(a.out/'observed_mask.npz',observed=mask)
(a.out/'metadata.json').write_text(json.dumps({'rows':len(filled),'channels':len(ids),'observed_fraction':float(mask.mean()),'first_timestamp':int(filled.index[0]),'last_timestamp':int(filled.index[-1]),'selection_file':str(a.selection),'note':'10-second bins; forward fill uses past only; discard leading rows with any missing channel'},indent=2))
print('Finished:',len(filled),'rows; observed fraction',float(mask.mean()),flush=True)
