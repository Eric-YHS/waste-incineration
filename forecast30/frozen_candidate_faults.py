import hashlib,json
from pathlib import Path
from ensemble_fault_replay import main
B=Path(__file__).resolve().parent
if __name__=='__main__':
    output=B/'round18'/'faults'
    if (output/'results.json').exists(): raise RuntimeError('Completed fault replay exists')
    for item in json.loads((B/'round17'/'frozen_manifest.json').read_text())['files']:
        assert hashlib.sha256((B/item['path']).read_bytes()).hexdigest()==item['sha256']
    main(episodes=[['release',f'2026-08-{day}T10:45:00'] for day in [26,28,30]],output=output,frozen=True)
