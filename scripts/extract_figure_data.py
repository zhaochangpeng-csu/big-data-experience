"""Extract compact source tables from the saved experiment outputs, without choosing a best-looking example."""
import argparse,csv,json
from pathlib import Path
import numpy as np
parser=argparse.ArgumentParser();parser.add_argument('--experiment-root',type=Path,required=True,help='Directory with full original predictions and histories');args=parser.parse_args()
exp=args.experiment_root; dest=Path(__file__).resolve().parents[1]/'source_data';dest.mkdir(exist_ok=True)
summary=json.loads((exp/'final_summary.json').read_text()); choice=json.loads((exp/'frozen_choice.json').read_text())['selected_model']; seeds=(41,42,43)
with (dest/'observed_mae_pairs.csv').open('w',newline='') as f:
 w=csv.writer(f); w.writerow(['seed','model','mae_cpu_pp'])
 for s,i in zip(seeds,range(3)):
  for model,label in [('baseline','TFEGRU'),('candidate','TFEGRU + Smooth L1')]: w.writerow([s,label,summary[model]['observed_targets']['mae_cpu_pp']['values'][i]])
source=np.load(exp/'final_eval/confirm/baseline_41/predictions.npz'); truth=source['truth'][:180,0]; prediction=source['prediction'][:180,0]; mask=source['observed'][:180,0]
with (dest/'baseline_trace.csv').open('w',newline='') as f:
 w=csv.writer(f); w.writerow(['minute','observed_cpu_percent','prediction_cpu_percent','observed']);
 for i,(x,y,m) in enumerate(zip(truth,prediction,mask)):w.writerow([i/6,float(x) if m else '',float(y),int(m)])
with (dest/'baseline_validation.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['seed','epoch','validation_mae_cpu_pp'])
 for s in seeds:
  with (exp/'confirm'/f'baseline_{s}'/'history.csv').open() as inp:
   for row in csv.DictReader(inp):w.writerow([s,row['epoch'],row['validation_mae_cpu_pp']])
(dest/'paired_effect.json').write_text(json.dumps({'seeds':list(seeds),'choice':choice,'point_estimate':summary['paired_difference_candidate_minus_baseline_mae_cpu_pp'],'confidence_interval':summary['paired_difference_block_bootstrap_95_ci_cpu_pp'],'block_length_seconds':3600,'resamples':10000,'unit':'CPU percentage points','target':'observed only'},indent=2))
(dest/'trace_provenance.json').write_text(json.dumps({'machine':json.loads((exp/'data_holdout'/'selected_machines.json').read_text())['machine_ids'][0],'selection':'first machine in sorted list; first 180 test timepoints; seed 41 baseline','period_seconds':10,'missing':'blank observed values'},indent=2))
