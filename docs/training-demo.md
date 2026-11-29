# Five-epoch training demonstration

The demonstration starts from random initialization and is separate from the main
released-checkpoint evaluation. Configuration: config/training-demo.json, profile
demo, five epochs, seed 0, batch size 128 and two CPU computation threads. It uses
the pinned small-image ResNet-18, the same normalization and full official training
and validation splits. No released checkpoint is used to initialize this model.

Commands:
- `pixi run test-training`: known-answer optimizer/RNG/scheduler restoration tests.
- `pixi run smoke-training`: one epoch using the first four training and two validation
  images per class, batch size eight; no test-set access or scientific claims.
- `pixi run train-demo`: the full five-epoch demonstration, after the smoke checks.

The original schedule milestones [50, 75] stay unchanged. Thus, the five-epoch demo
uses learning rate 0.001 throughout. It is an initial training segment, not a compressed
equivalent of the original experiment. Adam settings and normalization come from the
configuration. Training loss is reported as a sample-weighted mean; this reporting
choice differs from the upstream mean of batch losses and does not change optimization.

Select the checkpoint with the highest validation macro one-versus-rest AUC, retaining
the earlier epoch on a tie. Test data are loaded and evaluated only after training and
checkpoint selection finish. One short run is not comparable to the paper's full
100-epoch repeated-training experiment. The main reproduction remains the evaluation
of all three authors' released checkpoints.

## Progress, resume and reuse

Progress prints every ten batches and at each completed epoch. The earlier benchmark
suggests roughly 18 minutes for five epochs, plus overhead; this is an estimate.

Each completed epoch saves model, Adam state, scheduler state, CPU random-generator
state, separate shuffle-generator state, best weights and history. Two alternating
checkpoint files plus an atomic checksum pointer preserve the previous completed
epoch if interrupted while saving the next. These files may use a few hundred MB
of disk. They are generated artifacts and remain outside Git.

Rerunning the same command restores the last completed epoch. A partially trained
epoch repeats from its beginning. If training completed but final evaluation was
interrupted, the last training checkpoint is reused to finish evaluation.

Configuration, dataset, model source, code, lockfile and software/platform fingerprints
determine the run directory. Changes create a new directory; older runs are preserved.
Do not edit these inputs during a run if you expect to resume it. Completed-result
reuse also verifies output hashes. Smoke artifacts can never satisfy a demo run.

PyTorch deterministic algorithms are requested and random generators are seeded.
Exact reproducibility across different software releases or hardware is not promised:
https://docs.pytorch.org/docs/2.14/notes/randomness.html

## Outputs

results/training-demo/latest.json points to the latest completed demo directory:
- best_model.pth: validation-selected weights and scope metadata.
- learning-curve.tsv: training loss, validation loss/accuracy/AUC and timings by epoch.
- test-predictions.npz and test-confusion.tsv: final demo predictions and confusion counts.
- summary.json and manifest.json: interpretation, metrics, provenance and output hashes.
- progress.json and progress-0/1.pt: epoch-boundary recovery state.

The smoke test has a separate latest.json under results/smoke-training and omits test
predictions. It reads back its checkpoint and checks a forward pass before finishing.
Only successfully completed runs update latest.json; if a new attempt fails, an older
pointer still describes the earlier successful run. The main reproduction command
will not depend on demo training.
