# BloodMNIST training protocol

Status: CPU timing is complete; full retraining is deferred. The main project now reproduces evaluation of released checkpoints, with a separate five-epoch training demo. See scope-decision.md. No full experiment has been run.

## Target and sources

The optional full-training target is the BloodMNIST ResNet-18 (28) result from Table 3 of
[MedMNIST v2](https://doi.org/10.1038/s41597-022-01721-8): test AUC 0.998 and
accuracy 0.958, reported as means over at least three trials.

Sources reviewed:
- [Authors' training script](https://github.com/MedMNIST/experiments/blob/70b6b3a7ad7afddff1df2a3b735235830fbdb142/MedMNIST2D/train_and_eval_pytorch.py).
- [Authors' model definitions](https://github.com/MedMNIST/experiments/blob/70b6b3a7ad7afddff1df2a3b735235830fbdb142/MedMNIST2D/models.py).
- [Official metric definitions](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/evaluator.py).

The experiments revision is pinned to 70b6b3a7ad7afddff1df2a3b735235830fbdb142.
The reference model and license are copied under scripts/vendor/, with hashes in
metadata/model-source.json. The metric-definition link still follows the package's
main branch; verify and record the evaluator implementation when adding evaluation.

## Reference settings

| Setting | Full experiment |
| --- | --- |
| Data | Official BloodMNIST 28x28 RGB splits; no resplitting |
| Model | Authors' small-image ResNet-18, random initialization, eight outputs |
| Architecture | 3x3 stride-1 input convolution; residual block counts 2,2,2,2; adaptive average pooling |
| Input | Convert uint8 to float32 in [0,1], then (x - 0.5) / 0.5 per channel |
| Augmentation | None in the reference transformation |
| Batch size | 128; shuffle training data; keep final partial batch |
| Epochs | 100 |
| Loss | Unweighted cross entropy |
| Optimizer | Adam, initial learning rate 0.001 |
| Schedule | Multiply learning rate by 0.1 after epochs 50 and 75 |
| Checkpoint | Highest validation AUC; keep the earlier checkpoint on a tie |
| Metrics | Accuracy and mean one-versus-rest ROC AUC across the eight classes |

The reference loop completes all epochs and retains the best checkpoint; it does not
implement a patience-based early termination rule. Do not substitute an unmodified
ImageNet ResNet-18 for the small-image architecture.

## Project choices and declared differences

- Use CPU initially, with two PyTorch computation threads and zero data-loader workers.
  Measure runtime before selecting the practical full-run schedule.
- Use seeds 0, 1 and 2 for our repeated runs. These are our choices, not claimed original seeds.
- Explicit Adam defaults: betas (0.9, 0.999), epsilon 1e-8, weight decay 0, AMSGrad false.
- Use a modern Pixi-locked Python/PyTorch environment. Record versions and hardware;
  numerical equality with the historical environment is not assumed.
- Evaluate validation performance each epoch. Evaluate the test split only after
  selecting the checkpoint. The upstream loop also logs test metrics during training;
  we omit that repeated test evaluation and document the difference.
- Report individual seeds, their mean and variability, and the difference from the
  published values. A short or single-seed run is not the full benchmark reproduction.

## Current execution plan

The CPU timing test projected 5.83 hours per 100-epoch run and 17.49 hours for three
runs. These estimates exclude overhead. See scope-decision.md for the evidence.

- Main route: evaluate all three released ResNet-18 28x28 checkpoints, then build the
  report. This route does not train a model and must work without demo outputs.
- Demo route: config/training-demo.json, five epochs, seed 0. All other scientific
  settings are inherited from config/training.json. Milestones stay [50, 75], so
  the learning rate stays at 0.001 during the demo. Report its limitations explicitly.
- Full route: config/training.json, 100 epochs and three seeds; deferred and explicit.

Keep published-checkpoint evaluation, demo training, benchmarks and optional full
training in separate result directories. Never accept a demo or benchmark checkpoint
as a full-training output. The benchmark currently saves no checkpoint at all.

Training reuse must depend on matching data, code, configuration and environment
provenance. Released checkpoints must have source attribution and verified checksums.
The reproduce, train-demo, smoke-test and reproduce-full tasks are planned, not
implemented at this scope checkpoint.
