import json
from pathlib import Path
import urllib.request
import zipfile

root = Path('runs/external_linux').resolve()
request = urllib.request.Request('https://download.gomocup.com/ai/CARBON17.zip',
    headers={'User-Agent': 'Mozilla/5.0', 'Referer': 'https://gomocup.org/'})
with urllib.request.urlopen(request, timeout=60) as response:
    archive = root / 'CARBON17.zip'
    archive.write_bytes(response.read())
with zipfile.ZipFile(archive) as file:
    file.extractall(root / 'CARBON17')
files = list((root / 'CARBON17').rglob('*.exe'))
exe = next((p for p in files if 'pbrain' in p.name.lower()), files[0])
wrapper = root / 'CARBON17.sh'
wrapper.write_text("#!/bin/sh\nexport WINEDEBUG=-all\nexec /usr/lib/wine/wine64 '" + str(exe) + "'\n")
wrapper.chmod(0o755)
added = [dict(game='gomoku', path=str(wrapper), rating=1624),
         dict(game='xiangqi', path=str(root / 'fairy14'), rating=2050)]
existing = json.loads((root / 'anchors.json').read_text())
(root / 'anchors_added.json').write_text(json.dumps(added, indent=2))
(root / 'anchors_all.json').write_text(json.dumps(existing + added, indent=2))
print('Prepared CARBON17 and Fairy-Stockfish 2050', flush=True)
