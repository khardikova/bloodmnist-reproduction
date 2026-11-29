# BloodMNIST reproduction

Reproduce the **evaluation of three released ResNet-18 checkpoints** from the
MedMNIST v2 BloodMNIST 28×28 benchmark. A separate five-epoch training demo shows
training from random initialization on a laptop. Full 100-epoch, three-seed
retraining is deferred and is not part of the default workflow.

## Recorded results

| Experiment | Accuracy | Macro OvR AUC |
| --- | ---: | ---: |
| Released checkpoint 1 | 0.957907 | 0.997383 |
| Released checkpoint 2 | 0.960246 | 0.997815 |
| Released checkpoint 3 | 0.957322 | 0.997433 |
| Mean across released checkpoints | 0.958492 | 0.997544 |
| Sample SD across released checkpoints | 0.001547 | 0.000236 |
| Paper, rounded | 0.958 | 0.998 |

The means agree with the paper to three decimals. These are evaluations of
authors' trained weights, not independently retrained models or an ensemble.
All three released runs are included; none is selected using test performance.

The separate five-epoch seed-0 demo selected epoch 3 using validation AUC
(0.991352). Test accuracy was 0.858521 and test AUC 0.989663. Its short training
budget is not comparable to the full repeated-training benchmark.

Local Docker and Snakemake/Nextflow comparisons passed for all three released
models with zero observed probability difference. Evidence is recorded in
[containers/validation-0.1.0.json](containers/validation-0.1.0.json) and
[docs/workflow-comparison.json](docs/workflow-comparison.json). Each record
describes its own image, inputs or source revision, not every later commit.

## Reproduce

Use Linux x86-64, including Ubuntu under WSL2, Git and Pixi 0.84.2 (the version
used by CI). Python, Java, Quarto and workflow engines are installed from the
committed Pixi environment. Docker is only needed for container tasks.

```bash
git clone https://github.com/khardikova/bloodmnist-reproduction.git
cd bloodmnist-reproduction
pixi install --locked
pixi run check-project
pixi run reproduce
```

The first run downloads the 28×28 dataset (~35.5 MB) and the released weight
archive (~1.5 GB), verifies checksums, evaluates all three models and renders
`reports/bloodmnist-report.html`. Environment installation needs additional disk
space. On the development laptop a cached-input Snakemake run with fresh
inference took about 90 seconds; this is an observation, not a runtime guarantee.

**No training is launched by reproduce.** A fresh clone has no saved demo, so
the report explicitly omits its optional results. The README's demo numbers
remain historical observations. See [reproduction details](docs/reproduction.md).

## Commands

| Command | Purpose |
| --- | --- |
| `pixi run check-project` | Check documentation, attribution hashes and Git exclusions |
| `pixi run inspect-data` | Download/verify data and inspect the official splits |
| `pixi run report` | Render from existing verified evaluation results |
| `pixi run dry-snakemake` | Preview the Snakemake execution plan |
| `pixi run reproduce` | Run verification, evaluation and reporting via Snakemake |
| `pixi run run-nextflow` | Run the same stages in a separate Nextflow workspace |
| `pixi run compare-workflows` | Run fresh inference with both engines and compare results |
| `pixi run container-pin` | Record the official Pixi base image by digest |
| `pixi run container-build` | Build the current locked software image |
| `pixi run container-check` | Compare current host and container inference |
| `pixi run smoke-training` | Tiny training-code check; not a scientific result |
| `pixi run train-demo` | Explicit five-epoch training demonstration |
| `pixi run fresh-check` | Verify committed source in a fresh checkout/environment |

The exploration notebook is `notebooks/01-explore-bloodmnist.ipynb`.
Full retraining is specified in config/training.json but no supported
reproduce-full task is implemented. The measured CPU projection was about
17.5 hours for three full runs; full retraining remains deferred.

## How reproducibility is checked

Data and checkpoint checksums, pinned upstream source, pixi.lock, configuration,
software versions, predictions and metrics are recorded. Cached evaluations are
reused only when fingerprints and output hashes match. Workflow tasks recheck
inputs; their scheduling does not replace scientific validation. Training is
never selected by test performance.

CI checks the data, workflow helpers, Snakemake plan and Nextflow source. Local
evidence demonstrates full inference/reporting and the recorded engine/container
comparisons. CI does not download the large checkpoint archive or run full training.
Fresh-checkout and release status must be taken from their recorded evidence;
the existence of a verification command alone is not a successful test.

## Documentation and attribution

- [Project structure](docs/structure.md)
- [Reproduction and troubleshooting](docs/reproduction.md)
- [Scientific protocol](docs/training-protocol.md) and [scope decision](docs/scope-decision.md)
- [Source citations](docs/sources.md) and [third-party notices](THIRD_PARTY_NOTICES.md)
- [Docker](docs/containers.md), [Snakemake](docs/snakemake.md), [Nextflow](docs/nextflow.md)
- [Contributing](CONTRIBUTING.md), [conduct](CODE_OF_CONDUCT.md), [release checks](docs/release-checklist.md)

Original project code and documentation are MIT-licensed. Vendored MedMNIST
code retains Apache-2.0, with the attributed pytorch-cifar MIT notice included.
BloodMNIST images and the released checkpoint record use CC BY 4.0. The project
license does not relicense those upstream materials. Cite this project through
CITATION.cff and cite the upstream papers and data when using their results.
This is an educational benchmark reproduction, not a clinically validated system.
