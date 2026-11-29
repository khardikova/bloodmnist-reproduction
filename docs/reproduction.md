# Reproduction and fresh-checkout verification

## Normal reproduction

From a clone on Linux x86-64 or Ubuntu/WSL2:

```bash
pixi install --locked
pixi run check-project
pixi run reproduce
```

Use Pixi 0.84.2, matching CI. The first installation/download needs network access,
several GB for software, the ~35.5 MB image archive and ~1.5 GB checkpoint archive.
The scripts retain the archives and three selected checkpoints for verification.
No GPU is required. Evaluation uses two CPU threads; full training is not a
dependency. The development laptop had about 3.7 GiB RAM visible to WSL.

Output: reports/bloodmnist-report.html. The default workflow validates inputs,
runs accuracy/AUC tests, evaluates or reuses verified released-model results,
and renders the report. Results under results/released-evaluation/ include
probabilities, metrics, confusion matrices and provenance. See its latest.json.

Optional demo results are read if present. A fresh checkout has no demo and
must still render successfully. Launching train-demo is a separate explicit
choice. After lockfile changes it may start a new training fingerprint; use
report to view an existing demo without starting training again.

## Fresh checkout and new environment

Commit the current work first, then run:

```bash
pixi run fresh-check
```

The helper clones the committed local Git repository with --no-local, checks
out exactly that commit, creates a separate Pixi environment, and runs
check-project and reproduce. It does not copy existing evaluation or demo
results. Existing raw inputs are linked into the checkout and their checksums
are verified by the normal acquisition scripts. Package caches may be reused
by Pixi, but the installed project environment is separate.

This proves reproduction from committed source with verified cached inputs.
It does not test remote GitHub availability or a new download of every raw byte.
For the latter download path, explicitly run:

```bash
pixi run python scripts/verify_fresh_checkout.py --download-inputs
```

That option downloads another copy of the raw archives and requires additional
time, network traffic and disk. Neither mode runs training.

Evidence lives in results/fresh-check/<timestamp>/verification.json and execution.log.
The checkout, environment and report are retained for inspection; nothing is
automatically deleted. latest.json is updated only on success. The check also
requires a clean worktree after reproduction and a report without demo results.

## Troubleshooting

- Newer lockfile than supported: use the recorded Pixi version; do not regenerate
  the lockfile with an older tool.
- Checksum mismatch: stop and inspect the file/source. Do not rewrite hashes
  merely to accept altered bytes.
- Docker source mismatch: rebuild the image after code, documentation or lockfile
  changes, then validate it again.
- Failed workflow: read results/workflow-logs/ and the engine log. A failed
  attempt must not be treated as a successful result.
- Quarto source: executable fences must say python, spelled correctly.
- A terminal showing a Git diff pager exits with q; `git --no-pager diff` avoids it.

Do not run workflows that share the primary report/results concurrently. Isolated
comparison and fresh-check workspaces keep their own outputs, but sources and
raw inputs must still remain stable while they execute.
