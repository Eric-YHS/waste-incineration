"""Compact status of the specifically launched jobs; PID alone is not proof of life."""
import json,os
from pathlib import Path
B=Path(__file__).resolve().parent/'round23'
for path in sorted(B.glob('*.pid')):
    pid=int(path.read_text()); live=True
    try: os.kill(pid,0)
    except ProcessLookupError: live=False
    lines=path.with_suffix('.log').read_text(errors='replace').splitlines()
    epochs=[]
    for line in lines:
        if line.startswith('{'):
            try:
                row=json.loads(line)
                if 'epoch' in row: epochs.append(row)
            except json.JSONDecodeError: pass
    print(json.dumps(dict(job=path.stem,pid=pid,live=live,done=bool(lines and lines[-1]=='DONE'),
         latest=epochs[-1] if epochs else None,last_error=lines[-1] if lines and ('Error' in lines[-1] or 'Exception' in lines[-1]) else None)))
