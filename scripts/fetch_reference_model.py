"""Vendor the reviewed MedMNIST model and its license from a fixed commit."""
from pathlib import Path
import hashlib
import json
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "70b6b3a7ad7afddff1df2a3b735235830fbdb142"
BASE = f"https://raw.githubusercontent.com/MedMNIST/experiments/{COMMIT}/"
SOURCES = {
    "scripts/vendor/medmnist_models.py": "MedMNIST2D/models.py",
    "scripts/vendor/MedMNIST-LICENSE.txt": "LICENSE",
}


def prepare_files(root, fetch):
    revision = (root / "metadata/medmnist-experiments-ref.txt").read_text().split()[0]
    if revision != COMMIT:
        raise ValueError("The recorded upstream revision differs from the reviewed revision. Stop and review it.")
    payloads = {}
    records = []
    for local_path, upstream_path in SOURCES.items():
        url = BASE + upstream_path
        downloaded = fetch(url)
        payload = downloaded.replace(b'\r\n', b'\n')
        if local_path.endswith('.py'):
            compile(payload.decode('utf-8'), local_path, 'exec')
        elif b'Apache License' not in payload:
            raise ValueError("Unexpected upstream license response")
        payloads[local_path] = payload
        records.append({"path": local_path, "url": url,
                        "upstream_sha256": hashlib.sha256(downloaded).hexdigest(),
                        "sha256": hashlib.sha256(payload).hexdigest()})
    payloads['metadata/model-source.json'] = (json.dumps({
        "repository": "https://github.com/MedMNIST/experiments",
        "commit": COMMIT, "files": records,
        "modifications": "Model source and license normalized to LF line endings; no other edits."
    }, indent=2) + '\n').encode()
    payloads['scripts/vendor/README.md'] = (
        '# Vendored MedMNIST model\n\n'
        f'Source: https://github.com/MedMNIST/experiments/tree/{COMMIT}\n\n'
        'medmnist_models.py copies MedMNIST2D/models.py with LF line endings; code is otherwise unchanged.\n'
        'Copyright 2021- MedMNIST Team; Apache License 2.0, included in MedMNIST-LICENSE.txt.\n'
        'The original header credits kuangliu/pytorch-cifar and is preserved.\n'
        'Source URLs, revision and file hashes are recorded in metadata/model-source.json.\n'
        'Do not edit the vendored file; put project-specific behavior in separate scripts.\n'
    ).encode()
    payloads['scripts/vendor/__init__.py'] = b'"""Third-party models; see README.md and included license."""\n'
    # Check all destinations before creating files, so local edits are never silently overwritten.
    for relative, payload in payloads.items():
        destination = root / relative
        if destination.exists() and destination.read_bytes() != payload:
            raise ValueError(f"Refusing to replace a different existing file: {relative}")
    return payloads


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "BloodMNIST-reproduction/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def main():
    payloads = prepare_files(ROOT, fetch)
    for relative, payload in payloads.items():
        destination = ROOT / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            with destination.open('xb') as handle:
                handle.write(payload)
        print('Verified:', relative)
    print('OK: upstream model, license, attribution and source hashes recorded.')


if __name__ == '__main__':
    main()
