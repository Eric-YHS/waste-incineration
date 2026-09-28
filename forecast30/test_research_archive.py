"""Run delivered ZIP in a temporary directory with no project PYTHONPATH."""
import json,os,subprocess,sys,tempfile,zipfile,hashlib
from pathlib import Path
B=Path(__file__).resolve().parent
def main():
    archive=B/'delivery'/'steam30_research_frozen_r17.zip'
    with tempfile.TemporaryDirectory(prefix='steam_research_check_') as tmp:
        root=Path(tmp)
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist(): assert not name.startswith('/') and '..' not in Path(name).parts
            z.extractall(root)
        package=root/'steam30_research_frozen_r17'; env=dict(os.environ); env.pop('PYTHONPATH',None)
        check=subprocess.run([sys.executable,'verify_research_package.py'],cwd=package,env=env,capture_output=True,text=True,encoding='utf-8')
        assert check.returncode==0,check.stderr
        cli=subprocess.run([sys.executable,'research_replay.py','--input','example.jsonl'],cwd=package,env=env,capture_output=True,text=True,encoding='utf-8')
        assert cli.returncode==0,cli.stderr
        rows=[json.loads(line) for line in cli.stdout.splitlines()]; assert len(rows)==100
        for r in rows:
            for model in ['reference','candidate']:
                a=r[model]['monitoring']; assert a['issued']==a['scored']+a['unscored']+a['pending_labels']
        example=package/'example.jsonl'; example.write_bytes(example.read_bytes()+b'\n')
        tamper=subprocess.run([sys.executable,'research_replay.py','--input','example.jsonl'],cwd=package,env=env,capture_output=True,text=True,encoding='utf-8')
        assert tamper.returncode!=0 and 'Bundle file changed' in tamper.stderr
        result=dict(passed=True,archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),archive_bytes=archive.stat().st_size,
            isolated_extraction=True,example_records=100,paired_models=2,cli_accounting=True,tamper_rejected=True,
            scope='Local environment self-contained artifact test, not field or independent-month validation')
    (B/'delivery'/'research_package_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result))
if __name__=='__main__': main()
