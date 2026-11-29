# BloodMNIST reproduction

Goal: reproduce the BloodMNIST 28x28 ResNet-18 experiment from MedMNIST v2.
Current checkpoint: project layout, verified dataset download, and split inspection.
Training, reports, containers and workflow engines are planned, not implemented yet.

From the project root in Ubuntu:

```bash
pixi install
pixi run inspect-data
```

The first command creates pixi.lock, which must be committed to record exact versions.
The second downloads only bloodmnist.npz, checks the publisher's MD5, writes
metadata/data.sha256, marks the raw file read-only, and validates the official splits.
Data and generated results are excluded from Git. Commit the metadata and scripts.

See docs/roadmap.md for the full sequence and docs/sources.md for citations and licensing.
The training workload is not yet benchmarked on this laptop. Dataset size alone does
not determine training time; a timed CPU trial will come before full experiments.
