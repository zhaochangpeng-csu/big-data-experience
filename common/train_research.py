"""Train TFEGRU candidates; test is intentionally inaccessible in this script."""
import argparse,csv,json,random,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tfegru import TFEGRU,Windows

class Forecast(nn.Module):
    def __init__(self, channels, mode):
        super().__init__(); self.mode=mode; self.backbone=TFEGRU(channels)
    def forward(self,x):
        if self.mode!='local': return self.backbone(x)
        last=x[:,-1:,:]
        # A floor avoids division by near-zero over the five observed points.
        std=torch.sqrt(x.var(dim=1,unbiased=False,keepdim=True)+1e-6).clamp_min(.02).detach()
        centered=(x-last)/std
        return self.backbone(centered)*std+last

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',required=True,type=Path); ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--model',required=True,choices=['baseline','raw_huber','local']); ap.add_argument('--seed',required=True,type=int); ap.add_argument('--device',default='cpu'); ap.add_argument('--epochs',type=int,default=100); ap.add_argument('--patience',type=int,default=5)
    args=ap.parse_args(); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    args.out.mkdir(parents=True,exist_ok=False); (args.out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    values=pd.read_csv(args.data).iloc[:,1:].to_numpy(dtype=np.float32); n,c=values.shape
    a=int(n*.6); b=int(n*.8); look=5
    lo=values[:a].min(axis=0); span=np.ptp(values[:a],axis=0); span[span==0]=1
    scaled=(values-lo)/span
    loaders=[]
    for i,targets in enumerate([np.arange(look,a),np.arange(a,b)]):
        gen=torch.Generator().manual_seed(args.seed)
        loaders.append(DataLoader(Windows(scaled,targets-look),batch_size=128,shuffle=i==0,generator=gen,num_workers=0))
    model=Forecast(c,args.model).to(args.device)
    span_tensor=torch.tensor(span/100,device=args.device).reshape(1,1,-1)
    opt=torch.optim.Adam(model.parameters(),lr=.005); scheduler=torch.optim.lr_scheduler.ExponentialLR(opt,.9)
    best=float('inf'); patience=0; started=time.time()
    with (args.out/'history.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['epoch','train_objective','validation_mae_cpu_pp','validation_mse_normalized','seconds']); f.flush()
        for epoch in range(1,args.epochs+1):
            model.train(); total=0; count=0
            for x,y in loaders[0]:
                x=x.to(args.device); y=y.to(args.device); opt.zero_grad(set_to_none=True); pred=model(x)
                loss=F.mse_loss(pred,y) if args.model=='baseline' else F.smooth_l1_loss(pred*span_tensor,y*span_tensor,beta=.01)
                loss.backward(); opt.step(); total+=float(loss.item())*len(x); count+=len(x)
            model.eval(); mae=0; mse=0; nn_elements=0
            with torch.no_grad():
                for x,y in loaders[1]:
                    x=x.to(args.device); y=y.to(args.device); error=model(x)-y
                    mae+=float((error.abs()*span_tensor*100).sum().item()); mse+=float(error.square().sum().item()); nn_elements+=error.numel()
            mae/=nn_elements; mse/=nn_elements; scheduler.step(); elapsed=time.time()-started
            writer.writerow([epoch,total/count,mae,mse,elapsed]); f.flush()
            print(f'epoch={epoch} objective={total/count:.6f} val_mae_cpu_pp={mae:.6f} val_norm_mse={mse:.6f} seconds={elapsed:.1f}',flush=True)
            if mae<best:
                best=mae; patience=0; torch.save({'state_dict':model.state_dict(),'epoch':epoch,'val_mae_cpu_pp':best,'model':args.model,'seed':args.seed,'low':lo,'span':span},args.out/'best.pt')
            else:
                patience+=1
                if patience>=args.patience: break
    (args.out/'completed.json').write_text(json.dumps({'best_validation_mae_cpu_pp':best,'epochs':epoch,'seed':args.seed,'model':args.model,'elapsed_training_seconds':time.time()-started},indent=2))
    print('completed',args.model,args.seed,best,flush=True)
if __name__=='__main__': main()
