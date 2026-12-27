"""Put the UPF files listed in a manifest of pseudo/ into a directory and verify their sha256 (raises on mismatch).

SG15 is downloaded (login node):
    python fetch_pseudos.py pseudo/sg15-1.2 pseudo/MANIFEST.json
Our own sets lie in the folder pseudos/<set> of our private oncvpsp fork (branch xcsb) and are taken from a clone of it:
    python fetch_pseudos.py pseudo/r2SCAN-reg_sr pseudo/MANIFEST-r2SCAN-reg_sr.json <clone>
"""
import hashlib
import json
import os
import subprocess
import sys
import urllib.request


def main(target, manifest, clone=None):
    m, name = json.load(open(manifest)), os.path.basename(manifest).removeprefix("MANIFEST-").removesuffix(".json")
    os.makedirs(target, exist_ok=True)
    for el, entry in sorted(m["files"].items()):
        path = os.path.join(target, entry["file"])
        if not os.path.exists(path):
            if clone:
                data = subprocess.run(["git", "-C", clone, "show", f"xcsb:pseudos/{name}/{entry['file']}"], check=True, capture_output=True).stdout
            else:
                data = urllib.request.urlopen(m["url"] + entry["file"]).read()
            with open(path, "wb") as f:
                f.write(data)
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if digest != entry["sha256"]:
            raise RuntimeError(f"{entry['file']}: sha256 {digest} != manifest {entry['sha256']}")
        print(f"{el:3s} {entry['file']} ok")


if __name__ == "__main__":
    main(*sys.argv[1:4])
