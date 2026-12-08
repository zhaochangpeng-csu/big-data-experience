"""Summarize frozen, paired 3-seed results and block bootstrap the observed targets."""
import json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
choice=json.loads((root/'results/frozen_choice.json').read_text())['selected_model']; seeds=[41,42,43]
records={}; predictions={}
for m in ('baseline',choice):
    records[m]=[json.loads((root/'runs/final_eval/confirm'/f'{m}_{s}'/'metrics.json').read_text()) for s in seeds]
    predictions[m]=[np.load(root/'runs/final_eval/confirm'/f'{m}_{s}'/'predictions.npz') for s in seeds]
ref=predictions['baseline'][0]; mask=ref['observed']; truth=ref['truth']; size=len(truth)
for items in predictions.values():
    for d in items:
        assert np.array_equal(d['observed'],mask) and np.array_equal(d['truth'],truth)
loss={m:np.mean(np.stack([np.abs(d['prediction']-truth) for d in ds]),axis=0) for m,ds in predictions.items()}
block=360
# Sum errors within complete and final partial contiguous 1-hour blocks.
num=[]; base=[]; den=[]
for start in range(0,size,block):
    sl=slice(start,min(size,start+block)); valid=mask[sl]
    den.append(int(valid.sum())); num.append(float(((loss[choice][sl]-loss['baseline'][sl])*valid).sum())); base.append(float((loss['baseline'][sl]*valid).sum()))
num=np.array(num); den=np.array(den); base=np.array(base)
assert len(num)>1 and np.all(den>0)
rng=np.random.default_rng(20261208); boot=rng.integers(0,len(num),size=(10000,len(num)))
diff=num.sum()/den.sum(); ci=np.quantile(num[boot].sum(axis=1)/den[boot].sum(axis=1),[.025,.975])
result={'choice':choice,'baseline':{},'candidate':{},'paired_difference_candidate_minus_baseline_mae_cpu_pp':float(diff),'paired_difference_block_bootstrap_95_ci_cpu_pp':ci.tolist(),'block_length_seconds':3600,'blocks':len(num),'bootstrap_replicates':10000,'bootstrap_seed':20261208,'statistical_note':'conditional on fixed machines and training seeds; temporal block bootstrap is approximate, not across independent clusters'}
for out,m in [('baseline','baseline'),('candidate',choice)]:
    for split in ('observed_targets','all_targets'):
        result[out][split]={}
        for metric in ('mae_cpu_pp','mse_cpu_pp2','mae_normalized','mse_normalized'):
            v=np.array([r[split][metric] for r in records[m]])
            result[out][split][metric]={'mean':float(v.mean()),'sample_sd':float(v.std(ddof=1)),'values':v.tolist()}
base_mae=result['baseline']['observed_targets']['mae_cpu_pp']['mean']; new_mae=result['candidate']['observed_targets']['mae_cpu_pp']['mean']
result['observed_mae_relative_reduction_percent']=float((base_mae-new_mae)/base_mae*100)
(root/'runs/final_summary.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
