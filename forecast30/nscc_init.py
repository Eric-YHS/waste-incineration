"""Verify the project transfer and record the existing runtime."""
import json,hashlib,subprocess,sys
from pathlib import Path
B=Path(__file__).resolve().parent
manifest=json.loads((B/'nscc_transfer_manifest.json').read_text())
for name,digest in manifest.items():
    assert hashlib.sha256((B/name).read_bytes()).hexdigest()==digest,name
(B/'round5').mkdir(exist_ok=True)
info=json.loads(subprocess.check_output([sys.executable,str(B/'nscc_probe.py')]))
(B/'round5'/'runtime.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
print(json.dumps(dict(status='PASS transfer SHA256',files=len(manifest),runtime=info)),flush=True)
