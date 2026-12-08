"""Independent TFEGRU reimplementation and adaptive spectral residual comparison."""
import argparse
import csv
import json
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

class Windows(Dataset):
    def __init__(self, values, starts, length=5):
        self.values = torch.from_numpy(values.astype('float32'))
        self.starts = starts
        self.length = length
    def __len__(self): return len(self.starts)
    def __getitem__(self, i):
        t = self.starts[i]
        return self.values[t:t+self.length], self.values[t+self.length:t+self.length+1]

class TFEGRU(nn.Module):
    def __init__(self, channels, hidden=128, seq=5, dropout=.5, adaptive=False):
        super().__init__()
        self.channels, self.seq = channels, seq
        self.spectral = nn.Linear(5*(seq+1), 5*(seq+1), dtype=torch.complex64)
        self.dropout = dropout
        self.value = nn.Sequential(nn.Linear(1, hidden), nn.ReLU())
        self.conv = nn.Conv1d(hidden, hidden, 1)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.attn = nn.MultiheadAttention(hidden, hidden//64, batch_first=True)
        self.embedding = nn.Embedding(channels, hidden)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden*2, 1))
        self.gate = nn.Linear(2, 1) if adaptive else None
    def forward(self, x):
        batch, length, channels = x.shape
        last = x[:, -1:, :]
        centered = (x-last).transpose(1, 2).reshape(-1, length)
        spectrum = torch.stft(centered, n_fft=8, hop_length=1, center=True, return_complex=True)
        spectrum = self.spectral(spectrum.reshape(batch*channels, -1)).reshape(batch*channels, 5, length+1)
        if self.training:
            spectrum = torch.complex(nn.functional.dropout(spectrum.real, self.dropout, True), nn.functional.dropout(spectrum.imag, self.dropout, True))
        frequency = torch.istft(spectrum, n_fft=8, hop_length=1, center=True, length=length)
        if self.gate is not None:
            gate = torch.sigmoid(self.gate(torch.stack((centered, frequency), dim=-1))).squeeze(-1)
            frequency = gate * frequency
        features = self.value((centered + frequency).unsqueeze(-1))
        features = nn.functional.dropout(torch.tanh(self.conv(features.transpose(1,2))).transpose(1,2), .05, self.training)
        sequence, hidden = self.gru(features)
        query = hidden.transpose(0, 1)
        attended, _ = self.attn(query, sequence, sequence, need_weights=False)
        attended = (attended * query).reshape(batch, channels, -1)
        embedding = self.embedding(torch.arange(channels, device=x.device)).unsqueeze(0).expand(batch, -1, -1)
        return self.out(torch.cat((embedding, attended), dim=-1)).transpose(1,2) + last

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--model', choices=['baseline','adaptive'], required=True)
    p.add_argument('--seed', type=int, default=41)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--device', default='cuda:0')
    args=p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    values=pd.read_csv(args.data).iloc[:,1:].to_numpy(dtype=np.float32)
    n,c=values.shape; train_end=int(n*.6); val_end=int(n*.8); length=5
    low=values[:train_end].min(axis=0); span=values[:train_end].max(axis=0)-low
    span[span==0]=1
    scaled=(values-low)/span
    # Split by target time; validation and test use previous observed history only.
    ranges=[np.arange(length,train_end),np.arange(train_end,val_end),np.arange(val_end,n)]
    loaders=[DataLoader(Windows(scaled, r-length), batch_size=args.batch_size, shuffle=(i==0), num_workers=0) for i,r in enumerate(ranges)]
    model=TFEGRU(c,adaptive=args.model=='adaptive').to(args.device)
    optimizer=torch.optim.Adam(model.parameters(),lr=.005)
    scheduler=torch.optim.lr_scheduler.ExponentialLR(optimizer,gamma=.9)
    criterion=nn.MSELoss(); best=float('inf'); patience=0; started=time.time()
    with (args.out/'history.csv').open('w', newline='') as f:
        writer=csv.writer(f); writer.writerow(['epoch','train_mse','val_mse','seconds']); f.flush()
        for epoch in range(1,args.epochs+1):
            model.train(); total=0; count=0
            for x,y in loaders[0]:
                x=x.to(args.device); y=y.to(args.device); optimizer.zero_grad(set_to_none=True)
                loss=criterion(model(x),y); loss.backward(); optimizer.step()
                total+=loss.item()*len(x); count+=len(x)
            model.eval(); val=0; vn=0
            with torch.no_grad():
                for x,y in loaders[1]:
                    x=x.to(args.device); y=y.to(args.device)
                    val+=criterion(model(x),y).item()*len(x); vn+=len(x)
            val/=vn; scheduler.step(); elapsed=time.time()-started
            writer.writerow([epoch,total/count,val,elapsed]); f.flush()
            print(f'epoch={epoch} train_mse={total/count:.7f} val_mse={val:.7f} elapsed={elapsed:.1f}s',flush=True)
            if val < best:
                best=val; patience=0; torch.save(model.state_dict(),args.out/'best.pt')
            else:
                patience+=1
                if patience>=5: break
    model.load_state_dict(torch.load(args.out/'best.pt',map_location=args.device,weights_only=True)); model.eval()
    preds=[]; truth=[]
    with torch.no_grad():
        for x,y in loaders[2]:
            preds.append(model(x.to(args.device)).cpu().numpy()); truth.append(y.numpy())
    pred=np.concatenate(preds); true=np.concatenate(truth); error=pred-true
    raw_pred=pred*span+low; raw_true=true*span+low; raw_error=raw_pred-raw_true
    np.savez_compressed(args.out/'test_predictions.npz',prediction=raw_pred,truth=raw_true)
    mask=np.abs(raw_true)>1e-6
    metrics={'model':args.model,'seed':args.seed,'train_rows':train_end,'val_rows':val_end-train_end,'test_rows':n-val_end,'test_windows':len(pred),'best_validation_mse_normalized':best,'test_mse_normalized':float(np.mean(error**2)),'test_mae_normalized':float(np.mean(np.abs(error))),'test_mse_cpu_percent':float(np.mean(raw_error**2)),'test_mae_cpu_percent':float(np.mean(np.abs(raw_error))),'test_mape_nonzero_percent':float(np.mean(np.abs(raw_error[mask]/raw_true[mask]))*100),'mape_excluded_zero_fraction':float(1-mask.mean()),'training_seconds':time.time()-started,'scaler':'per channel min/max fit on training rows only','split':'chronological target times 60/20/20; history crosses boundaries','device':args.device}
    (args.out/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__': main()
