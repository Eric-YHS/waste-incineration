"""Change only seed pair in isolated fixed-mixture engine."""
import hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent
if __name__=='__main__':
    if (B/'round21'/'results.json').exists(): raise RuntimeError('Confirmation already evaluated; preserve result')
    for item in json.loads((B/'round17'/'frozen_manifest.json').read_text())['files']:
        assert hashlib.sha256((B/item['path']).read_bytes()).hexdigest()==item['sha256']
    source=(B/'round20_engine.py').read_text(encoding='utf-8'); assert source.count('for seed in [42,123]')==1
    source=source.replace('for seed in [42,123]','for seed in [777,2026]')
    path=B/'round21_engine.py'; path.write_text(source,encoding='utf-8'); scope={'__file__':str(path),'__name__':'round21_engine'}
    exec(compile(source,str(path),'exec'),scope); scope['main'](out=B/'round21')
