"""Verify the actual ZIP outside the project, without inherited PYTHONPATH."""
import hashlib,json,os,subprocess,sys,tempfile,zipfile
from pathlib import Path
B=Path(__file__).resolve().parent

def main():
    archive=B/'delivery/steam_multihorizon_r23.zip'; env=dict(os.environ); env.pop('PYTHONPATH',None)
    with tempfile.TemporaryDirectory(prefix='steam-multihorizon-zip-') as directory:
        with zipfile.ZipFile(archive) as z: z.extractall(directory)
        root=Path(directory)/'steam_multihorizon_r23'
        checked=subprocess.run([sys.executable,'verify_multihorizon_bundle.py'],cwd=root,env=env,capture_output=True,text=True,check=True)
        cli=subprocess.run([sys.executable,'multihorizon_stream.py','--input','example.jsonl'],cwd=root,env=env,capture_output=True,text=True,encoding='utf-8',check=True)
        rows=[json.loads(line) for line in cli.stdout.splitlines()]; assert len(rows)==360
        assert all(x['scored']>0 for x in rows[-1]['monitoring'].values())
        # Integrity validation must reject a changed weight before any model is loaded.
        weights=next((root/'round23').glob('*.pt')); weights.write_bytes(weights.read_bytes()+b'altered')
        failed=subprocess.run([sys.executable,'verify_multihorizon_bundle.py'],cwd=root,env=env,capture_output=True,text=True)
        assert failed.returncode!=0 and 'AssertionError' in failed.stderr
    result=dict(passed=True,archive_bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                extracted_selftest=json.loads(checked.stdout),cli_records=len(rows),tamper_rejected=True,scope='Actual extracted package in same installed Python environment; not cross-platform certification')
    (B/'delivery/multihorizon_archive_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result))

if __name__=='__main__': main()
