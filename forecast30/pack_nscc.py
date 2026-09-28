"""Transfer only this project's processed data/code/checkpoints; no credentials."""
import tarfile,json,hashlib
from pathlib import Path
B=Path(__file__).resolve().parent
files=[B/'data.npz',B/'data_contract.json',B/'train_sequence.py',B/'round3_train.py',B/'round3_protocol.json',
       B/'round4_train.py',B/'round4'/'features.npz',B/'round4'/'feature_audit.json',B/'round5_protocol.json']
files+=list((B/'round3').glob('rates_tcn12*.pt'))+list((B/'round3').glob('*_scaler.npz'))
files+=list((B/'round3').glob('rates_tcn12_*_42.json'))+list((B/'round3').glob('rates_tcn12_*_123.json'))
manifest={str(p.relative_to(B)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
(B/'nscc_transfer_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
with tarfile.open(B/'nscc_project.tgz','w:gz') as tar:
    for p in files+[B/'nscc_transfer_manifest.json']: tar.add(p,arcname=str(p.relative_to(B)).replace('\\','/'))
print(json.dumps(dict(files=len(files),bytes=(B/'nscc_project.tgz').stat().st_size)),flush=True)
