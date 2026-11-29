"""Fetch only the 28x28 dataset; never silently replace a bad existing file."""
from pathlib import Path
import csv
import hashlib
import os
import shutil
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]

def digest(path, algorithm):
    value = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()

def main():
    with (ROOT / "metadata/sources.tsv").open(encoding="utf-8", newline="") as handle:
        source, = list(csv.DictReader(handle, delimiter="\t"))
    target = ROOT / source["local_path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if digest(target, "md5") != source["md5"]:
            raise SystemExit("Existing dataset has the wrong checksum. Stop and investigate: " + str(target))
    else:
        print("Downloading BloodMNIST 28x28 (about 35.5 MB)...", flush=True)
        fd, temporary = tempfile.mkstemp(prefix=".bloodmnist-", dir=target.parent)
        temporary = Path(temporary)
        try:
            with os.fdopen(fd, "wb") as output:
                request = urllib.request.Request(source["url"], headers={"User-Agent": "BloodMNIST-reproduction/0.1"})
                with urllib.request.urlopen(request, timeout=120) as response:
                    shutil.copyfileobj(response, output)
            if digest(temporary, "md5") != source["md5"]:
                raise SystemExit("Downloaded checksum does not match Zenodo. Dataset was not installed.")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    checksum = digest(target, "sha256")
    record = ROOT / "metadata/data.sha256"
    line = f"{checksum}  {source['local_path']}\n"
    if record.exists() and record.read_text(encoding="utf-8") != line:
        raise SystemExit("Saved SHA256 differs from this file. Stop and investigate.")
    record.write_text(line, encoding="utf-8")
    target.chmod(0o444)
    print("OK: BloodMNIST MD5 verified; SHA256 recorded; raw file is read-only.")

if __name__ == "__main__":
    main()
