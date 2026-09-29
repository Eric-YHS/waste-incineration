"""Issue four point horizons every 5s; each forecast matures independently."""
from collections import Counter,deque
import numpy as np
import pandas as pd
from multihorizon_common import HORIZONS

class MultiHorizonStream:
    def __init__(self,predictor):
        self.predictor=predictor; self.last=None; self.last_received=None
        self.rows={}; self.quality={}; self.pending={}; self.status=Counter()
        self.grid_slots=0; self.missing_grid_slots=0
        self.counts={int(h):dict(issued=0,scored=0,unscored=0) for h in HORIZONS}
        self.errors={int(h):deque(maxlen=720) for h in HORIZONS}
        self.direction={int(h):deque(maxlen=720) for h in HORIZONS}

    def push(self,record):
        t=pd.Timestamp(record['timestamp']); received=pd.Timestamp(record['received_at'])
        if pd.isna(t) or pd.isna(received): raise ValueError('Invalid timestamp')
        if (t.tz is None)!=(received.tz is None): raise ValueError('Timezone awareness differs')
        if self.last is not None and (t.tz is None)!=(self.last.tz is None): raise ValueError('Timezone awareness changed')
        if self.last is not None and t<=self.last: raise ValueError('Observation timestamps must increase')
        if received<t or (self.last_received is not None and received<self.last_received): raise ValueError('Invalid receive timestamp')
        names=self.predictor.names; values=record['values']; quality=record['quality']
        if not all(n in values and n in quality for n in names): raise ValueError('Missing required measurement/quality field')
        row={n:float(values[n]) if values[n] is not None else np.nan for n in names}
        on_grid=t.value%(5*10**9)==0
        elapsed=int(t.value//(5*10**9)-self.last.value//(5*10**9)) if self.last is not None else int(on_grid)
        self.grid_slots+=elapsed; self.missing_grid_slots+=elapsed-int(on_grid)
        feedback=[]
        for expired in [k for k in self.pending if k<t]:
            for prior in self.pending.pop(expired): self.counts[prior['horizon_seconds']]['unscored']+=1
        for prior in self.pending.pop(t,[]):
            h=prior['horizon_seconds']
            if quality[names[0]]=='GOOD' and np.isfinite(row[names[0]]):
                error=prior['prediction']-row[names[0]]
                direction=bool(np.sign(prior['prediction']-prior['current_flow'])==np.sign(row[names[0]]-prior['current_flow']))
                self.counts[h]['scored']+=1; self.errors[h].append(abs(error)); self.direction[h].append(direction)
                feedback.append(dict(prior,actual=row[names[0]],error=error,direction_correct=direction))
            else: self.counts[h]['unscored']+=1
        self.last=t; self.last_received=received; self.rows[t]=row; self.quality[t]={n:quality[n] for n in names}
        cutoff=t-pd.Timedelta(seconds=self.predictor.history_seconds)
        for old in [k for k in self.rows if k<cutoff]: self.rows.pop(old); self.quality.pop(old)
        forecast=None
        if on_grid:
            if min(self.rows)>cutoff:
                forecast=dict(origin=str(t),status='unavailable',reason='warmup',predictions=[])
            else:
                v=pd.DataFrame.from_dict(self.rows,orient='index'); q=pd.DataFrame.from_dict(self.quality,orient='index')
                forecast=self.predictor.predict(v,q,t,received)
                predictions=forecast['predictions']
                if predictions and {x['horizon_seconds'] for x in predictions}!=set(HORIZONS.tolist()):
                    raise ValueError('Predictor must return all configured horizons')
                if len(predictions) not in [0,len(HORIZONS)]: raise ValueError('Duplicate/incomplete horizon output')
                for item in predictions:
                    h=int(item['horizon_seconds']); target=t+pd.Timedelta(seconds=h)
                    if not np.isfinite(item['prediction']): raise ValueError('Non-finite prediction')
                    if pd.Timestamp(item['target_time'])!=target: raise ValueError('Incorrect forecast target time')
                    self.pending.setdefault(target,[]).append(dict(origin=str(t),target_time=str(target),horizon_seconds=h,
                        prediction=float(item['prediction']),current_flow=row[names[0]]))
                    self.counts[h]['issued']+=1
            self.status[forecast['status']]+=1
        monitoring={}
        pending_counts=Counter(x['horizon_seconds'] for group in self.pending.values() for x in group)
        for h,c in self.counts.items():
            pending=pending_counts[h]
            assert c['issued']==c['scored']+c['unscored']+pending
            monitoring[str(h)]=dict(c,pending=pending,recent_mae=float(np.mean(self.errors[h])) if self.errors[h] else None,
                recent_direction_all=float(np.mean(self.direction[h])) if self.direction[h] else None,
                coverage=c['issued']/self.grid_slots if self.grid_slots else None)
        return dict(timestamp=str(t),forecast=forecast,matured_feedback=feedback,monitoring=monitoring,
                    expected_grid_slots=self.grid_slots,missing_grid_slots=self.missing_grid_slots,status_counts=dict(self.status))

def main():
    import argparse,json,sys
    import torch
    from multihorizon_common import B
    from multihorizon_predictor import MultiHorizonPredictor
    p=argparse.ArgumentParser(); p.add_argument('--directory',default=str(B/'round23')); p.add_argument('--stem'); p.add_argument('--input',default='-'); args=p.parse_args()
    from pathlib import Path
    stem=args.stem or json.loads((Path(args.directory)/'release_selection.json').read_text())['selected']['config']+'_release_42'
    torch.set_num_threads(2); stream=MultiHorizonStream(MultiHorizonPredictor(args.directory,stem))
    source=sys.stdin if args.input=='-' else open(args.input,encoding='utf-8')
    try:
        for line in source:
            if line.strip(): print(json.dumps(stream.push(json.loads(line)),ensure_ascii=False,allow_nan=False),flush=True)
    finally:
        if source is not sys.stdin: source.close()

if __name__=='__main__': main()
