"""Final evaluation only, run after the candidate and protocol are frozen."""
import argparse,json,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch.utils.data import DataLoader
from tfegru import Windows
from train_research import Forecast

p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,required=True); p.add_argument('--mask',type=Path); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--device',default='cpu'); a=p.parse_args()
frozen=Path(__file__).resolve().parents[1] / 'results/frozen_choice.json'
if not frozen.is_file(): raise SystemExit('Select and freeze the model before testing.')
ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
if ck['model'] not in ('baseline',json.loads(frozen.read_text())['selected_model']): raise SystemExit('Checkpoint is not the frozen model or baseline.')
values=pd.read_csv(a.data).iloc[:,1:].to_numpy(dtype=np.float32); n,c=values.shape; split=int(n*.8)
lo=ck['low']; span=ck['span']; scaled=(values-lo)/span
starts=np.arange(split,n)-5
loader=DataLoader(Windows(scaled,starts),batch_size=128,shuffle=False,num_workers=0)
model=Forecast(c,ck['model']).to(a.device); model.load_state_dict(ck['state_dict']); model.eval(); preds=[]
with torch.no_grad():
    for x,_ in loader:
        preds.append(model(x.to(a.device)).cpu().numpy()[:,0,:])
pred_scaled=np.concatenate(preds); truth_scaled=scaled[split:]
pred=pred_scaled*span+lo; truth=values[split:]; err=pred-truth
mask=np.load(a.mask)['observed'][split:] if a.mask else np.ones_like(truth,dtype=bool)
if mask.shape!=truth.shape: raise ValueError('observed mask shape mismatch')
def metrics(m):
    e=err[m]; ne=(pred_scaled-truth_scaled)[m]
    return {'count':int(m.sum()),'mae_cpu_pp':float(np.abs(e).mean()),'mse_cpu_pp2':float((e**2).mean()),'mae_normalized':float(np.abs(ne).mean()),'mse_normalized':float((ne**2).mean())}
allmask=np.ones_like(mask,dtype=bool)
a.out.mkdir(parents=True,exist_ok=False)
report={'model':ck['model'],'seed':ck['seed'],'best_epoch':ck['epoch'],'validation_mae':ck['val_mae_cpu_pp'],'all_targets':metrics(allmask),'observed_targets':metrics(mask),'observed_fraction':float(mask.mean()),'selection':'frozen before this test evaluation'}
np.savez_compressed(a.out/'predictions.npz',prediction=pred,truth=truth,observed=mask)
(a.out/'metrics.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
