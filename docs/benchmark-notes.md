# CPU timing checkpoint

Run `pixi run benchmark-training` from the project root after fetching the reviewed
reference model with `python scripts/fetch_reference_model.py`.

The model is copied unmodified from MedMNIST/experiments commit
70b6b3a7ad7afddff1df2a3b735235830fbdb142, with its license and attribution.
Its 28x28 architecture and reference training settings were reviewed at that revision.

Default timing: one training warm-up plus five measured optimizer steps, then one
validation warm-up plus three measured inference batches. Batch size and computation
threads come from config/training.json. The soft 120-second budget is checked between
batches, not during a batch. The timer starts after imports, input checks and model setup.
Close an unused Jupyter server before timing, to reduce competing work.

This updates temporary weights in memory but never writes a model checkpoint. It does
not access test images or labels. Its JSON reports are saved separately under
results/benchmark/ and cannot substitute for scientific experiment results.

The projected time includes training and validation every epoch plus final test
inference. It excludes metric calculations, disk I/O, model snapshots, setup, extra
training-set evaluation and long-run thermal slowdown. The range based on fastest and
slowest measured batches is descriptive, not a confidence interval.

Peak memory is the Linux benchmark process's resident high-water mark, not total WSL
memory consumption. A complete trainer may use more memory. If the operating system
kills the process, the benchmark may not leave a JSON report; preserve the terminal output.

For a valid estimate, at least two measured batches in each phase are required.
Every invocation writes a new JSON report, preserving earlier timing measurements.
Model source, dataset, training configuration, lockfile and benchmark script hashes
are included so that a timing result can be traced to its inputs.
