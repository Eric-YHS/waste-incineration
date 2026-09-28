"""One replay on the already-seen last five days after locking the architecture."""
import argparse
import numpy as np
import torch
from round3_train import B,run
from round3_guard import main as guard

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int,default=42); a=ap.parse_args()
    torch.set_num_threads(2); z=np.load(B/'data.npz')
    fold=dict(name='release',train_end='2026-08-21',tune_end='2026-08-26',eval_end='2026-08-31T00:00:01')
    run('rates_tcn12',fold,a.seed,z,B/'round3')
    guard('rates_tcn12',a.seed,True)
    print('DONE',flush=True)
