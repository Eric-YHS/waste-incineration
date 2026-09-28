"""Frozen existing selection recipe; final five days remain seen development."""
from pathlib import Path
from round11_seed_ensemble import main
B=Path(__file__).resolve().parent
if __name__=='__main__':
    if (B/'round17'/'results.json').exists(): raise RuntimeError('Selection already exists; preserve frozen candidate')
    main(out=B/'round17',folds=[dict(name='release',train_end='2026-08-21',tune_end='2026-08-26',eval_end='2026-08-31T00:00:01')])
