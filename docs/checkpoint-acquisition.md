# Acquire and verify released checkpoints

Source: https://zenodo.org/records/7782114, DOI 10.5281/zenodo.7782114.
Authors: Jiancheng Yang and Rui Shi. License: CC BY 4.0.

The official weights_bloodmnist.zip archive is about 1.5 GB. Its published MD5 is
e49ce8a3502481309eb21f193d8c2f77. We download the complete archive to verify that
published checksum, then extract only resnet18_28_1.pth, resnet18_28_2.pth and
resnet18_28_3.pth. Each selected checkpoint is about 44.8 MB in the archive listing.

## Commands

- `pixi run download-checkpoints`: download, verify and extract.
- `pixi run check-checkpoints`: verify checkpoint hashes, strictly load each state
  dictionary into the pinned model and check a two-image synthetic forward pass.

The compatibility check is not a dataset evaluation. It produces no accuracy or AUC.
Both commands avoid model training. The download task streams chunks to disk; it
does not hold the whole archive in RAM. Allow about 2.2 GiB of free disk space initially.

## Files and provenance

- `data/raw/checkpoints/`: the retained ZIP archive and three read-only checkpoints;
  excluded from Git by the existing raw-data ignore rule.
- `metadata/checkpoint-source.json`: the release source specification.
- `metadata/checkpoints.json`: actual ZIP member paths, sizes, archive MD5/SHA256
  and extracted checkpoint SHA256 values. Commit this manifest.
- `metadata/checkpoints.sha256`: checksum list for the three extracted files; commit it.
- `results/checkpoint-validation.json`: generated compatibility report; not committed.

Extraction uses only the three requested basenames, requires an unambiguous match,
and does not unpack other archive contents. ZIP CRC checks are performed while reading.
Different existing checkpoints or metadata are not silently replaced.

## Interrupted downloads and later runs

Interrupted downloads leave a .part file. Rerunning resumes it when the server supports
byte ranges; otherwise it restarts that incomplete download. The downloader retries
network failures up to three times. A checksum mismatch stops extraction and retains
the file for investigation. Do not disable checksum checking to get past an error.

An already verified archive is reused on later runs. The files are rechecked; the full
archive is not downloaded again. The retained archive plus checkpoints uses roughly
1.7 GB of disk. Removing the archive is not required for this checkpoint.

Use PyTorch's restricted weights loader and strict state-dictionary matching. A loading
failure requires inspecting the format; the script does not fall back to arbitrary
pickle execution. Successful loading establishes compatibility, not scientific accuracy.
