# Scope decision: prioritize evaluation reproduction

Decision date: 2026-11-29. The user chose released-checkpoint evaluation as the main
reproduction, a five-epoch training demonstration, and deferred full retraining.

## Evidence

The reported local benchmark used batch size 128, two CPU threads and the pinned
small-image ResNet-18 (11,172,936 parameters). Training batches took 2.003-2.342 s;
validation inference batches took 0.593-0.689 s, excluding warm-ups.
Peak process memory was 1,161 MiB, with 3.71 GiB visible to WSL.

Projected compute time: 5.83 hours for one 100-epoch run and 17.49 hours for three.
Five epochs are roughly 18 minutes by extrapolation. These estimates omit overhead
and long-run slowdown and do not guarantee full-run memory requirements.
The original local report is results/benchmark/cpu-timing-1795915192782706810.json.
No full trained checkpoint was produced by that test.

## Decision and consequences

- Main outcome: recompute test predictions and metrics from all three released
  ResNet-18 28x28 checkpoints. This is inference/evaluation reproduction; it does not
  establish independent reproduction of the training procedure.
- Demo: five epochs, seed 0, full training/validation data and the same architecture.
  Keep the original schedule milestones [50, 75], with no learning-rate drop during
  these first five epochs. This is a short initial training segment, not a compressed
  equivalent of 100 epochs. Never tune against the test set.
- Full retraining: retain config/training.json and the reference protocol. It remains
  an optional future experiment and is not a dependency of normal reproduction.
- Released-checkpoint run IDs are not seed values. Compare individual results and
  their mean transparently; exact agreement with the paper is an outcome to test.
- The 1.5 GB official weights archive contains three needed 44.8 MB checkpoints.
  Availability is verified from its listing; payload compatibility is not yet tested.

## Completion criteria

A fresh checkout must reproduce the main evaluation and report with documented
downloads and locked software. Demonstration training must have its own command,
configuration, results and status. CI smoke tests must remain clearly separated from
research results. Snakemake and Nextflow must use the same verified inputs and scripts.

Source: https://zenodo.org/records/7782114 and its weights_bloodmnist.zip preview.
