"""Re-evaluate identical recipe on canonical inference exports, retain original results."""
from pathlib import Path
B=Path(__file__).resolve().parent
if __name__=='__main__':
    source=(B/'round21_engine.py').read_text(encoding='utf-8')
    anchor="B/directory/f'{config}_{f}_{seed}_predictions.npz'"; assert source.count(anchor)==1
    source=source.replace(anchor,"B/'round21'/'canonical'/f'{config}_{f}_{seed}_predictions.npz'")
    path=B/'round21_canonical_engine.py'; path.write_text(source,encoding='utf-8'); scope={'__file__':str(path),'__name__':'round21_canonical_engine'}
    exec(compile(source,str(path),'exec'),scope); scope['main'](out=B/'round21'/'canonical_evaluation')
