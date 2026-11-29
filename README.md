# BloodMNIST: evaluation reproduction and a short training demo

This project reproduces evaluation of released BloodMNIST 28x28 ResNet-18 models
from MedMNIST v2, and demonstrates a small training run on a laptop.

## Scientific scope

| Track | Work | Interpretation |
| --- | --- | --- |
| Main reproduction | Evaluate the authors' three released ResNet-18 28x28 checkpoints on the official test split | Reproduction of inference and evaluation using existing trained models |
| Training demo | Train the same architecture from scratch for five epochs with seed 0 | A shortened demonstration, not reproduction of the full training result |
| Optional full retraining | Train for 100 epochs with seeds 0, 1 and 2 | A future attempt to reproduce training, explicitly requested and run separately |

For the main track, use all three released checkpoints, report each result and their
mean, and compare with Table 3 of the paper. Do not select a checkpoint based on its
test score. Upstream run numbers 1-3 are identifiers, not known random seeds.
All three checkpoints have passed checksum, strict weight-loading and synthetic forward-pass checks. Test-set evaluation completed: mean accuracy 0.958492 and AUC 0.997544, matching the paper to three decimal places. This is reproduction of evaluation using released weights, not independent retraining.

## Why this scope?

A short local CPU benchmark projected about 5.83 hours per 100-epoch run, or 17.49
hours for three runs. Peak benchmark-process memory was 1,161 MiB. These are timing
projections and a short-run memory measurement, not full-run measurements.
Five epochs are projected to take about 18 minutes plus overhead. Per-checkpoint inference times are recorded in the evaluation summary.

See [the scope decision](docs/scope-decision.md) and [training protocol](docs/training-protocol.md).

## What currently works

- Verified dataset download and official split validation.
- GitHub Actions checks for the locked environment and dataset.
- Executable exploration notebook, figures, class counts and provenance.
- CPU environment checks and a bounded training/inference timing test.
- A pinned upstream model with its license and source hashes.
- Verified acquisition and compatibility checks for all three released checkpoints.
- Released-checkpoint evaluation and a completed five-epoch training demo.
- Executable Quarto report from verified saved results.

From the project root in Ubuntu:

```bash
pixi install --locked
pixi run inspect-data
pixi run explore-run
```

The timing task is `pixi run benchmark-training`. It saves no trained checkpoint.

## Evaluate the released checkpoints

After installing the locked environment, run:

```bash
pixi run test-evaluation
pixi run evaluate-checkpoints
```

The first command checks metric calculations against known answers. The second
evaluates all three released models on the official test split without training.
Outputs include predictions, confusion matrices, individual metrics, their mean,
sample standard deviation and comparison with the rounded published values.

Results live under results/released-evaluation/. Its latest.json points to the most
recent successful result folder. Matching completed outputs are reused only after
their inputs, code, environment and saved-file hashes are verified. Changed inputs
create a new folder instead of overwriting an older result.

See [evaluation details](docs/evaluation.md). A successful run does not automatically
mean the published values agree; the numerical comparison is reported explicitly.

## Five-epoch training demonstration

```bash
pixi run test-training
pixi run smoke-training
pixi run train-demo
```

The demo starts from random initialization, uses the complete training and validation
splits, and selects the best epoch by validation AUC. It evaluates test performance
only after all five epochs. It retains the original learning-rate milestones, so
no learning-rate decay occurs during this short run.

The smoke test uses tiny balanced training/validation subsets and does not evaluate
the test split. Its artifacts live separately and do not count as scientific results.

Demo outputs live under results/training-demo/; smoke outputs under
results/smoke-training/. Each has a latest.json pointer. Completed matching runs are
reused. Interrupted runs resume from their last fully saved epoch when rerun with
the same inputs, configuration, code and environment. An interrupted partial epoch
is repeated. See [training-demo details](docs/training-demo.md).

## Planned commands — not implemented yet

| Command | Intended behavior |
| --- | --- |
| `pixi run reproduce-full` | Explicit full retraining and its separate report/results |
| `pixi run smoke-test` | Tiny code checks suitable for CI, never counted as scientific results |

The report works without demo results and identifies whether a completed demo is available. Training tasks will reuse outputs only when their recorded inputs,
configuration, code and environment match. The full-training task remains optional.

## Data and model provenance

Raw images and checkpoints stay outside Git. Commit source URLs, checksums, scripts,
configuration and pixi.lock. The 28x28 image archive is about 35.5 MB. The authors'
BloodMNIST weight archive is about 1.5 GB and contains multiple model families;
the three relevant checkpoints are about 44.8 MB each, as listed by Zenodo.
Run `pixi run download-checkpoints` to download and verify the archive once, and
`pixi run check-checkpoints` to check model compatibility. Existing files are verified
and reused. These tasks do not train a model.

- [MedMNIST v2 paper](https://doi.org/10.1038/s41597-022-01721-8)
- [Official image dataset](https://zenodo.org/records/10519652)
- [Released weights and predictions](https://zenodo.org/records/7782114)
- [Checkpoint archive listing](https://zenodo.org/records/7782114/preview/weights_bloodmnist.zip?include_deleted=0)
- [Project sources and licensing](docs/sources.md)

## Reproducibility tools

The project retains the LTEE-style folders and planned Git/PR checkpoints, Pixi,
Jupyter, Quarto, Docker, Snakemake, Nextflow and release documentation.
See [the updated roadmap](docs/roadmap.md) for the remaining work.

## Report from saved results

```bash
pixi run report
```

This renders reports/bloodmnist-report.html, with embedded figures, from completed
released-checkpoint results and, when present, a completed five-epoch demo.
It verifies recorded output hashes and never launches inference or training.
Historical runs retain their original environment provenance when the reporting
environment changes. See [reporting details](docs/reporting.md).

The completed five-epoch seed-0 demo selected epoch 3 by validation AUC (0.991352).
Its test accuracy was 0.858521 and test AUC 0.989663. These are demonstration
results, not a full repeated-training reproduction. Tables and figures in the
report are read from the saved results, not from these README observations.

## Docker packaging and comparison

Run the following from Ubuntu/WSL with a working Docker daemon:

```bash
pixi run container-pin
pixi run container-build
pixi run container-check
```

The base image is pinned by digest in containers/base-image.txt. The image installs
the default environment with pixi install --locked. Data, downloaded weights,
local environments and generated results are excluded from the build context.
The check evaluates all three released checkpoints on the host and in Docker,
then compares prediction order, labels, probabilities and metrics. It performs
no training. A changed environment may require fresh host inference.

Container outputs are isolated under results/container-validation/; existing
training results are preserved. A successful comparison is recorded in a timestamped
comparison.json, with results/container-validation/latest.json pointing to it.
See [Docker instructions](docs/containers.md) for details and validation limits.

## Reproduce with Snakemake

```bash
pixi run dry-snakemake
pixi run reproduce
```

The dry run shows the plan without executing it. Reproduce is an alias for
run-snakemake: verify/download data and released checkpoints, test metric/report
helpers, evaluate the three released models, and render the report. Training
is not part of this workflow. A completed demo is included in the report if
available; otherwise its absence is stated.

The task deliberately uses --forceall to recheck externally stored inputs and
saved results on every invocation. The evaluation script reuses only verified
results with matching input/code/environment fingerprints. Report rendering
runs again. This is workflow orchestration with caching inside the scientific
scripts, not a claim that Snakemake skips all unchanged jobs.

Logs: results/workflow-logs/. Stage success records: results/workflow-state/.
Final output: reports/bloodmnist-report.html. See [workflow details](docs/snakemake.md).

## Nextflow and workflow comparison

```bash
pixi run test-nextflow
pixi run lint-nextflow
pixi run run-nextflow
# To run BOTH engines with separate fresh evaluation outputs:
pixi run compare-workflows
```

Run either run-nextflow or compare-workflows as needed; the comparison already
runs Nextflow, so running both commands consecutively is unnecessary.
The comparison creates a separate project workspace for each engine, shares
raw inputs by directory symlink, and performs fresh inference in both. It
compares all three released models using the established prediction/metric
checks. No model training is performed and primary report/results stay intact.

Outputs: results/nextflow-runs/ or results/workflow-comparison/, each with a
latest.json pointer to its latest successful attempt. Each engine has a report
inside its project/reports/ directory. See [Nextflow details](docs/nextflow.md).
