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
Architecture compatibility and checkpoint loading still need verification.

## Why this scope?

A short local CPU benchmark projected about 5.83 hours per 100-epoch run, or 17.49
hours for three runs. Peak benchmark-process memory was 1,161 MiB. These are timing
projections and a short-run memory measurement, not full-run measurements.
Five epochs are projected to take about 18 minutes plus overhead. Evaluation time
will be measured after loading the released checkpoints.

See [the scope decision](docs/scope-decision.md) and [training protocol](docs/training-protocol.md).

## What currently works

- Verified dataset download and official split validation.
- GitHub Actions checks for the locked environment and dataset.
- Executable exploration notebook, figures, class counts and provenance.
- CPU environment checks and a bounded training/inference timing test.
- A pinned upstream model with its license and source hashes.

From the project root in Ubuntu:

```bash
pixi install --locked
pixi run inspect-data
pixi run explore-run
```

The timing task is `pixi run benchmark-training`. It saves no trained checkpoint.

## Planned commands — not implemented yet

| Command | Intended behavior |
| --- | --- |
| `pixi run reproduce` | Verify inputs, evaluate released checkpoints and build the report; no training dependency |
| `pixi run train-demo` | Run the five-epoch demonstration, reusing valid completed results when available |
| `pixi run reproduce-full` | Explicit full retraining and its separate report/results |
| `pixi run smoke-test` | Tiny code checks suitable for CI, never counted as scientific results |

The default report must work without demo results and clearly identify whether the
demo was run. Training tasks will reuse outputs only when their recorded inputs,
configuration, code and environment match. The full-training task remains optional.

## Data and model provenance

Raw images and checkpoints stay outside Git. Commit source URLs, checksums, scripts,
configuration and pixi.lock. The 28x28 image archive is about 35.5 MB. The authors'
BloodMNIST weight archive is about 1.5 GB and contains multiple model families;
the three relevant checkpoints are about 44.8 MB each, as listed by Zenodo.
The archive download/extraction route has not yet been implemented.

- [MedMNIST v2 paper](https://doi.org/10.1038/s41597-022-01721-8)
- [Official image dataset](https://zenodo.org/records/10519652)
- [Released weights and predictions](https://zenodo.org/records/7782114)
- [Checkpoint archive listing](https://zenodo.org/records/7782114/preview/weights_bloodmnist.zip?include_deleted=0)
- [Project sources and licensing](docs/sources.md)

## Reproducibility tools

The project retains the LTEE-style folders and planned Git/PR checkpoints, Pixi,
Jupyter, Quarto, Docker, Snakemake, Nextflow and release documentation.
See [the updated roadmap](docs/roadmap.md) for the remaining work.
