"""Isolated experiment, preserving frozen round17 training recipe source."""
from pathlib import Path
B=Path(__file__).resolve().parent
if __name__=='__main__':
    import hashlib,json
    for item in json.loads((B/'round17'/'frozen_manifest.json').read_text())['files']:
        assert hashlib.sha256((B/item['path']).read_bytes()).hexdigest()==item['sha256'],item['path']
    source=(B/'round11_seed_ensemble.py').read_text(encoding='utf-8')
    anchor="        vd=y[vi+6]-y[vi]; td=y[ti+6]-y[ti]"
    assert source.count(anchor)==1
    source=source.replace(anchor,"        vp=.5*vp+.5*vc; tp=.5*tp+.5*tc\n"+anchor)
    path=B/'round20_engine.py'; path.write_text(source,encoding='utf-8')
    scope={'__file__':str(path),'__name__':'round20_engine'}
    exec(compile(source,str(path),'exec'),scope)
    scope['main'](out=B/'round20')
