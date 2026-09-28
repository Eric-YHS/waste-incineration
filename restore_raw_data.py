"""Restore the original archive without overwriting different local data."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

B = Path(__file__).resolve().parent

def main():
    manifest = json.loads((B/'data_inventory.json').read_text(encoding='utf-8'))
    archive = B/manifest['archive']['path']
    if hashlib.sha256(archive.read_bytes()).hexdigest() != manifest['archive']['sha256']:
        raise ValueError('Archive hash mismatch. Run git lfs pull before restoring.')
    dest = B/archive.stem
    count = 0
    with zipfile.ZipFile(archive) as z:
        entries = {x.filename:x for x in z.infolist() if not x.is_dir()}
        assert set(entries) == {x['member'] for x in manifest['members']}
        for item in manifest['members']:
            target = (dest/item['member']).resolve()
            if not target.is_relative_to(dest.resolve()):
                raise ValueError('Archive path escapes data directory')
            if target.exists():
                if hashlib.sha256(target.read_bytes()).hexdigest() != item['sha256']:
                    raise ValueError('Existing file differs; refusing overwrite: '+str(target))
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as temp:
                    temp_path = Path(temp.name)
                    with z.open(entries[item['member']]) as source:
                        shutil.copyfileobj(source,temp)
                try:
                    if hashlib.sha256(temp_path.read_bytes()).hexdigest() != item['sha256']:
                        raise ValueError('Extracted data hash mismatch')
                    temp_path.rename(target)
                finally:
                    if temp_path.exists(): temp_path.unlink()
            count += 1
    print(f'PASS: {count} original files restored or verified in {dest}')

if __name__=='__main__': main()
