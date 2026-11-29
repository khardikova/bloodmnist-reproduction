"""Download the official archive, verify it, and extract only the three target checkpoints."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NAMES = [f'resnet18_28_{i}.pth' for i in (1, 2, 3)]
EXPECTED_MD5 = 'e49ce8a3502481309eb21f193d8c2f77'
MAX_ARCHIVE_BYTES = 2 * 1024**3


def hashes(path):
    md5, sha = hashlib.md5(), hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024**2), b''):
            md5.update(chunk)
            sha.update(chunk)
    return {'md5': md5.hexdigest(), 'sha256': sha.hexdigest()}


def transfer(url, partial):
    """Resume when supported; otherwise safely restart our own incomplete file."""
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {'User-Agent': 'BloodMNIST-reproduction/0.1', 'Accept-Encoding': 'identity'}
    if offset:
        headers['Range'] = f'bytes={offset}-'
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=90) as response:
        status = response.status
        if status == 206:
            match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
            if not match or int(match[1]) != offset:
                raise ValueError('Unexpected resume response; partial file left intact.')
            total = int(match[3])
            mode = 'ab'
        elif status == 200:
            if offset:
                print('Server did not support resuming; restarting the incomplete download.', flush=True)
            offset = 0
            mode = 'wb'
            total = int(response.headers['Content-Length']) if response.headers.get('Content-Length') else None
        else:
            raise ValueError(f'Unexpected HTTP status: {status}')
        if total and total > MAX_ARCHIVE_BYTES:
            raise ValueError('Unexpected archive size; stopping before download.')
        received, last_report = offset, time.monotonic()
        print(f'Downloading official weights archive; starting at {received / 1024**2:.0f} MiB.', flush=True)
        with partial.open(mode) as output:
            while True:
                chunk = response.read(4 * 1024**2)
                if not chunk:
                    break
                received += len(chunk)
                if received > MAX_ARCHIVE_BYTES:
                    raise ValueError('Download exceeded the expected size limit.')
                output.write(chunk)
                if time.monotonic() - last_report >= 10:
                    suffix = f' / {total / 1024**2:.0f} MiB' if total else ' MiB'
                    print(f'Downloaded {received / 1024**2:.0f}{suffix}', flush=True)
                    last_report = time.monotonic()
        if total is not None and received != total:
            raise OSError(f'Incomplete download: received {received} of {total} bytes. Rerun to resume.')


def ensure_archive(url, target, expected_md5):
    partial = target.with_suffix(target.suffix + '.part')
    if target.exists():
        print('Verifying the existing archive...', flush=True)
        result = hashes(target)
        if result['md5'] != expected_md5:
            raise ValueError('Existing archive checksum mismatch. It was not replaced; investigate before retrying.')
        return result
    # A completed download may remain as .part if interrupted during final verification.
    if partial.exists() and hashes(partial)['md5'] == expected_md5:
        partial.replace(target)
        target.chmod(0o444)
        return hashes(target)
    remaining = max(0, MAX_ARCHIVE_BYTES - (partial.stat().st_size if partial.exists() else 0))
    if shutil.disk_usage(target.parent).free < remaining + 200 * 1024**2:
        raise ValueError('Insufficient free disk space for the archive and checkpoints; allow about 2.2 GiB initially.')
    for attempt in range(3):
        try:
            transfer(url, partial)
            break
        except (urllib.error.URLError, OSError) as error:
            if attempt == 2:
                raise RuntimeError(f'Download interrupted; the .part file is retained. Rerun to retry. Details: {error}') from error
            print(f'Download interrupted ({error}); retrying in 5 seconds...', flush=True)
            time.sleep(5)
    print('Download complete. Checking the publisher MD5...', flush=True)
    result = hashes(partial)
    if result['md5'] != expected_md5:
        raise ValueError('Downloaded archive MD5 does not match the publisher. The .part file was retained; no checkpoints extracted.')
    partial.replace(target)
    target.chmod(0o444)
    return result


def extract_selected(archive, destination, names):
    """Read selected ZIP entries into fixed filenames; never use extractall."""
    records = []
    with zipfile.ZipFile(archive) as zipped:
        selected = {}
        for name in names:
            matches = [item for item in zipped.infolist()
                       if not item.is_dir() and PurePosixPath(item.filename).name == name
                       and '__MACOSX' not in PurePosixPath(item.filename).parts]
            if len(matches) != 1:
                raise ValueError(f'Expected exactly one archive member named {name}; found {len(matches)}')
            if matches[0].file_size > 100 * 1024**2:
                raise ValueError(f'Unexpected checkpoint size: {name}')
            selected[name] = matches[0]
        destination.mkdir(parents=True, exist_ok=True)
        # Stage all selected files and validate existing targets before installing any.
        with tempfile.TemporaryDirectory(prefix='.checkpoint-extract-', dir=destination) as temporary:
            staged = Path(temporary)
            for name, member in selected.items():
                candidate = staged / name
                with zipped.open(member) as source, candidate.open('wb') as output:
                    shutil.copyfileobj(source, output, length=1024**2)
                if candidate.stat().st_size != member.file_size:
                    raise ValueError(f'Incomplete extraction: {name}')
                sha = hashes(candidate)['sha256']
                target = destination / name
                if target.exists() and hashes(target)['sha256'] != sha:
                    raise ValueError(f'Existing checkpoint differs from verified archive: {name}. It was not replaced.')
                records.append({'name': name, 'archive_member': member.filename,
                                'bytes': member.file_size, 'sha256': sha})
            for record in records:
                target = destination / record['name']
                if not target.exists():
                    (staged / record['name']).replace(target)
                target.chmod(0o444)
                print(f"Verified checkpoint: {record['name']} ({record['bytes'] / 1024**2:.1f} MiB)", flush=True)
    return records


def write_metadata(root, source, archive, archive_hashes, records):
    for record in records:
        record['path'] = (archive.parent / record['name']).relative_to(root).as_posix()
    manifest = {
        'schema_version': 1, 'source_record': source['record_url'], 'license': source['license'],
        'archive': {'url': source['archive_url'], 'path': archive.relative_to(root).as_posix(),
                    'bytes': archive.stat().st_size, **archive_hashes},
        'checkpoints': records,
        'status': 'archive_checksum_and_extracted_bytes_verified_model_loading_not_yet_checked'
    }
    payloads = {
        'metadata/checkpoints.json': json.dumps(manifest, indent=2) + '\n',
        'metadata/checkpoints.sha256': ''.join(f"{item['sha256']}  {item['path']}\n" for item in records)
    }
    for relative, content in payloads.items():
        path = root / relative
        if path.exists() and path.read_text(encoding='utf-8') != content:
            raise ValueError(f'Existing {relative} differs from these inputs; no metadata was overwritten.')
    for relative, content in payloads.items():
        path = root / relative
        if not path.exists():
            path.write_text(content, encoding='utf-8', newline='\n')


def main():
    source = json.loads((ROOT / 'metadata/checkpoint-source.json').read_text())
    if source['archive_md5'] != EXPECTED_MD5 or source['required_basenames'] != NAMES:
        raise ValueError('Source specification differs from the reviewed BloodMNIST release.')
    folder = ROOT / 'data/raw/checkpoints'
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / 'weights_bloodmnist.zip'
    archive_hashes = ensure_archive(source['archive_url'], archive, source['archive_md5'])
    print('OK: archive matches publisher MD5.', flush=True)
    records = extract_selected(archive, folder, NAMES)
    write_metadata(ROOT, source, archive, archive_hashes, records)
    print('OK: three checkpoints extracted and SHA256 recorded in metadata/checkpoints.sha256.')
    print('Archive and checkpoints retained under data/raw/checkpoints/ and excluded from Git.')
    print('No model evaluation or training was performed.')


if __name__ == '__main__':
    main()
