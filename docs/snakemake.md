# Snakemake workflow

Use the locked default Pixi environment from the project root:

```bash
pixi run test-workflow
pixi run dry-snakemake
pixi run reproduce
```

Snakemake is installed with the other project dependencies, so its shell rules
use the same Python and libraries as the existing scripts. There are no nested
Conda environments or Docker invocations in this workflow. The local scheduler
has two cores; checkpoint loading and evaluation each request both cores.

## Graph

```mermaid
flowchart LR
    data[Verify data and inspect splits] --> evaluate[Evaluate three released checkpoints]
    weights[Verify released checkpoints] --> evaluate
    tests[Test metrics and report validation] --> evaluate
    evaluate --> report[Render Quarto report]
```

Each stage delegates to the existing tested scientific scripts. It writes a
success receipt only after all commands and output checks finish. A failed
repeat removes its earlier receipt, retains its command log, and blocks
dependent rules. Logs and receipts live under results/ and are ignored by Git.
Snakemake also records its execution history under .snakemake/.

## Why every stage runs on each invocation

The supported task uses --forceall intentionally. Raw inputs and content-addressed
evaluation directories are managed by the download/evaluation scripts. They are
not Snakemake-owned directory outputs: deleting or recreating those directories
could erase older results. Receipts encode completion of verification; they are
not substitutes for verifying the underlying files again.

Every run checks dataset/checkpoint hashes, validates cached evaluation outputs
or performs inference if the fingerprint changed, and renders the current report.
Do not remove --forceall and assume all external files are still valid merely
because stage receipts exist. The dry-run task includes the same option, so its
plan accurately describes the supported execution policy.

The archive is downloaded only if absent. The checkpoint acquisition script
rehashes the archive and checks the extracted files. A fresh checkout therefore
needs internet access and disk space for the published ~1.5 GB weights archive.
Once inputs exist, the main scientific work is CPU inference, not training.

## Environment changes and optional training

Installing Snakemake changes pixi.lock, which can change the evaluation fingerprint.
The first workflow run may perform fresh inference and produce a new result
directory. The original training demo remains untouched and the report can read
it with its original environment provenance. No rule calls train_demo.py.

The previously recorded Docker comparison refers to its original image and
source hashes. This Snakemake change does not retroactively validate a new
container image. Current Docker verification would require rebuilding first.

## Outputs and evidence

- results/workflow-state/{data,checkpoints,tests,evaluate,report}.json:
  stage completion, command list, timestamps, lockfile/workflow/script/log hashes,
  and verified artifact hashes or result identifiers.
- results/workflow-logs/: per-stage command output (replaced on each attempt).
- reports/bloodmnist-report.html and results/report/render-manifest.json:
  rendered report and the existing reporting provenance.

Historical scientific run directories are preserved. Stage receipts and logs
describe the latest attempt; they are not an append-only audit history.
Do not run manual evaluation/report commands concurrently with the workflow,
because they share latest-result pointers and the report output.

## CI

Workflow checks install the locked environment, test stage failure handling,
and construct the full Snakemake dry-run DAG. They do not download weights or
claim to reproduce the numerical benchmark in CI. Existing data checks remain
separate. Local successful execution is required to validate the full workflow.

References:
- https://snakemake.readthedocs.io/en/stable/getting_started/installation.html
- https://snakemake.readthedocs.io/en/stable/executing/cli.html
- https://pixi.prefix.dev/latest/reference/cli/pixi/task/alias/
