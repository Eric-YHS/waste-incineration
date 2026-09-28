"""JSONL replay/stream adapter. Observed timestamps are never relabelled as fresh."""
import argparse,json,sys
from collections import deque,Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from robust_predictor import RobustPredictor

class SteamStream:
    def __init__(self,predictor):
        self.predictor=predictor; self.rows={}; self.qualities={}; self.pending={}
        self.last=None; self.last_received=None; self.errors=deque(maxlen=720); self.scored=0; self.unscored=0
        self.status_counts=Counter(); self.grid_slots=0; self.missing_grid_slots=0; self.issued=0

    def push(self,record):
        t=pd.Timestamp(record['timestamp']); received=pd.Timestamp(record['received_at'])
        if pd.isna(t) or pd.isna(received): raise ValueError('Invalid timestamp')
        if (t.tz is None)!=(received.tz is None): raise ValueError('Timestamp timezone mismatch')
        if self.last is not None and (t.tz is None)!=(self.last.tz is None): raise ValueError('Stream timezone awareness changed')
        if self.last is not None and t<=self.last: raise ValueError('Timestamps must strictly increase')
        if received<t: raise ValueError('received_at precedes observation')
        if self.last_received is not None and received<self.last_received: raise ValueError('Receive timestamps must not decrease')
        values=record['values']; quality=record['quality']; names=self.predictor.names
        if not all(n in values and n in quality for n in names): raise ValueError('Missing required signal or quality field')
        row={n:float(values[n]) if values[n] is not None else np.nan for n in names}
        grid_ns=5*10**9; on_grid=t.value%grid_ns==0
        elapsed_slots=int(t.value//grid_ns-self.last.value//grid_ns) if self.last is not None else int(on_grid)
        self.grid_slots+=elapsed_slots; self.missing_grid_slots+=elapsed_slots-int(on_grid)
        # Score forecasts only when their exact target observation has arrived.
        feedback=None
        for expired in [k for k in self.pending if k<t]:
            self.pending.pop(expired); self.unscored+=1
        if t in self.pending:
            prior=self.pending.pop(t)
            if quality[names[0]]=='GOOD' and np.isfinite(row[names[0]]):
                error=prior-row[names[0]]; self.errors.append(abs(error)); self.scored+=1
                feedback=dict(target_time=str(t),prediction=prior,observed=row[names[0]],error=error)
            else: self.unscored+=1
        self.last=t; self.last_received=received; self.rows[t]=row; self.qualities[t]={n:quality[n] for n in names}
        cutoff=t-pd.Timedelta(seconds=340)
        for old in [k for k in self.rows if k<cutoff]:
            self.rows.pop(old); self.qualities.pop(old)
        forecast=None
        # The model was trained on 5-second point samples, not 1-second averages.
        if on_grid:
            if min(self.rows)>cutoff:
                forecast=dict(status='unavailable',reason='warmup',prediction=None,origin=str(t))
            else:
                v=pd.DataFrame.from_dict(self.rows,orient='index'); q=pd.DataFrame.from_dict(self.qualities,orient='index')
                forecast=self.predictor.predict(v,q,t,received)
                if forecast['prediction'] is not None:
                    self.pending[t+pd.Timedelta(seconds=30)]=forecast['prediction']; self.issued+=1
            self.status_counts[forecast['status']]+=1
        return dict(timestamp=str(t),sampling_status='grid_observation' if on_grid else 'between_grid_observations',forecast=forecast,matured_feedback=feedback,
                    monitoring=dict(scored=self.scored,unscored=self.unscored,window_n=len(self.errors),
                                    issued=self.issued,pending_labels=len(self.pending),expected_grid_slots=self.grid_slots,
                                    missing_grid_slots=self.missing_grid_slots,status_counts=dict(self.status_counts),
                                    prediction_coverage=self.issued/self.grid_slots if self.grid_slots else None,
                                    recent_mae=float(np.mean(self.errors)) if self.errors else None))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--directory',default=str(Path(__file__).resolve().parent/'round5'))
    p.add_argument('--stem',default='pressure_invariant_release_42'); p.add_argument('--input',default='-'); a=p.parse_args()
    torch.set_num_threads(2); stream=SteamStream(RobustPredictor(a.directory,a.stem))
    source=sys.stdin if a.input=='-' else open(a.input,encoding='utf-8')
    try:
        for line in source:
            if line.strip(): print(json.dumps(stream.push(json.loads(line)),ensure_ascii=False,allow_nan=False),flush=True)
    finally:
        if source is not sys.stdin: source.close()

if __name__=='__main__': main()
