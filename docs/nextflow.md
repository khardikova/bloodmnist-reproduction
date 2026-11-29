# Local Nextflow and independent workflow comparison

The project locks Nextflow 26.10.x and OpenJDK 21 through Pixi. Use Ubuntu/WSL.
No global Nextflow, separate Java installer, cluster executor or retraining is
required. `pixi run lint-nextflow` checks the DSL2 source before execution.

## Commands

- `pixi run run-nextflow`: run Nextflow alone in a new project workspace.
- `pixi run compare-workflows`: run Snakemake, then Nextflow, in two separate
  new workspaces and compare their released-checkpoint evaluations.
- `pixi run reproduce`: the established Snakemake workflow in the primary project.
- `pixi run test-nextflow`: validate workspace isolation and comparison behavior.

The comparison includes Nextflow, so it is unnecessary to run run-nextflow first.
Each engine verifies data, checkpoints and metrics helpers, evaluates all three
released models and renders a report. Both start with no released-evaluation
cache. Identical input fingerprints can therefore occur in two distinct result
directories that were computed independently; they do not imply reused outputs.

## Workspace layout

results/workflow-comparison/<UTC timestamp>/ contains:

- snakemake/project/ and nextflow/project/: copied scientific source, config,
  metadata and the same pixi.lock. Their results and reports are separate.
- Each project/data/raw is a symlink to the original raw-input directory.
  The existing acquisition scripts verify these inputs. No 1.5 GB archive copy
  or separate package environment is made.
- If a completed demo exists, its verified final artifacts are copied into
  each project for reporting, about 43 MB per workspace. Optimizer/progress
  checkpoints are excluded. Training never runs.
- Each engine has execution.log and run.json with source hashes, receipt hashes,
  evaluation fingerprint and report provenance.
- nextflow/work/: Nextflow task working directories; trace.tsv and
  execution-report.html record Nextflow execution details.
- comparison.json is written only after both workflows and the comparison pass.
- attempt.json records running, complete or failed status. Only a successful
  attempt updates the parent latest.json pointer.

Standalone Nextflow uses results/nextflow-runs/<UTC timestamp>/ with the same
nextflow/ subdirectory layout. Primary released-evaluation pointers and HTML
are not changed by these isolated runs.

## Scheduling and caching

Nextflow processes pass stage receipt files through channels to establish
dependencies. The evaluation process waits for data, checkpoint and test stages;
report rendering waits for evaluation. Processes call the same Python stage
runner as Snakemake, with an engine label recorded in each success receipt.

This implementation intentionally uses a local shared project workspace inside
each engine's attempt. It is not a portable cluster/cloud workflow: process
tasks access that workspace by absolute path. The wrapper shell-quotes paths
before passing them to Nextflow and selects the active Pixi Python explicitly.
The Nextflow config is supplied with -C to exclude personal config overrides.

Process caching is disabled to ensure repeated checks run; the wrapper also
creates a new workspace each time. Do not add -resume expecting the main
workflow's historical evaluation to satisfy this comparison. Each engine gets
two CPU threads; Nextflow queues one task at a time. Its Java heap defaults to
512 MB unless NXF_OPTS was already set by the user. Engines run sequentially.

## Comparison and limits

All evaluation output hashes are verified first. Scientific inputs, software
versions, lockfile and evaluation code must agree. Sample indices, true labels
and predicted labels must match exactly. Probability tolerances are atol=1e-6,
rtol=1e-5; metric tolerance is 1e-8 with no relative allowance. These are the
same predefined tolerances used for Docker validation. HTML and timings are
not compared byte-for-byte: paths, execution durations and render identifiers
can differ. Each report is checked against its own rendering manifest and
must reference that engine's evaluation fingerprint.

The evidence tests orchestration equivalence for inference on this machine.
It does not reproduce training, validate distributed execution or establish
cross-hardware numerical identity. Do not modify project sources or run other
workflow commands concurrently with comparison. Source changes during a run
cause the wrapper to stop rather than record a successful comparison.

Existing Docker evidence remains evidence for its original image. Adding
Nextflow changes the lockfile; revalidating a current image requires rebuilding.

References:
- https://docs.seqera.io/nextflow/install
- https://docs.seqera.io/nextflow/cache-and-resume
- https://docs.seqera.io/nextflow/reference/cli/run
