"""Prepare official Gomocup references with executable Wine launchers."""
import json
from pathlib import Path
import subprocess
import urllib.request
import zipfile


def main():
    root = Path("runs/external_linux").resolve()
    root.mkdir(parents=True, exist_ok=True)
    anchors = []
    for tag, rating in (("EULRING16", 1268), ("PELA23", 1549)):
        archive = root / (tag + ".zip")
        request = urllib.request.Request("https://download.gomocup.com/ai/" + tag + ".zip", headers={"User-Agent": "Mozilla/5.0", "Referer": "https://gomocup.org/"})
        with urllib.request.urlopen(request, timeout=60) as response:
            archive.write_bytes(response.read())
        directory = root / tag
        with zipfile.ZipFile(archive) as file:
            file.extractall(directory)
        files = list(directory.rglob("*.exe"))
        exe = next((p for p in files if "pbrain" in p.name.lower()), files[0])
        wrapper = root / (tag + ".sh")
        wrapper.write_text("#!/bin/sh\nexport WINEDEBUG=-all\nexec /usr/lib/wine/wine64 '" + str(exe) + "'\n")
        wrapper.chmod(0o755)
        anchors.append(dict(game="gomoku", path=str(wrapper), rating=rating))
    release = json.load(urllib.request.urlopen("https://api.github.com/repos/fairy-stockfish/Fairy-Stockfish/releases/tags/fairy_sf_14"))
    print([a["name"] for a in release["assets"]], flush=True)
    asset = next(a for a in release["assets"] if "largeboard" in a["name"] and "exe" not in a["name"] and "modern" in a["name"])
    fairy = root / "fairy14"
    urllib.request.urlretrieve(asset["browser_download_url"], fairy)
    fairy.chmod(0o755)
    for rating in (1350, 1800):
        anchors.append(dict(game="xiangqi", path=str(fairy), rating=rating))
    (root/"anchors.json").write_text(json.dumps(anchors, indent=2))
    for anchor in anchors:
        if anchor["game"] == "gomoku":
            result = subprocess.run([anchor["path"]], input="START 15\nEND\n",
                                    capture_output=True, text=True, timeout=60)
            print(anchor, result.stdout[:500], result.stderr[-500:], flush=True)
    print(subprocess.run([str(fairy)], input="uci\nquit\n",
                         capture_output=True, text=True).stdout, flush=True)


if __name__ == "__main__":
    main()
