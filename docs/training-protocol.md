# BloodMNIST training protocol

Status: specification and environment preparation. No trainer or full experiment has been run at this checkpoint.

## Target and sources

Reproduce the BloodMNIST ResNet-18 (28) result from Table 3 of
[MedMNIST v2](https://doi.org/10.1038/s41597-022-01721-8): test AUC 0.998 and
accuracy 0.958, reported as means over at least three trials.

Sources reviewed:
- [Authors' training script](https://github.com/MedMNIST/experiments/blob/main/MedMNIST2D/train_and_eval_pytorch.py).
- [Authors' model definitions](https://github.com/MedMNIST/experiments/blob/main/MedMNIST2D/models.py).
- [Official metric definitions](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/evaluator.py).

Record the experiments repository revision in `metadata/medmnist-experiments-ref.txt`
before committing this checkpoint. Before implementation, retrieve that exact revision,
recheck the settings below, and preserve the applicable upstream license and attribution
for reused code. The links above identify files but follow a moving branch.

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

## Runtime and reuse plan

Before any full experiment, benchmark a small number of real optimizer steps using
the intended architecture, input shape and batch size. Measure validation separately,
record memory use, and describe the extrapolated runtime as an estimate.

Future smoke tests check code on tiny inputs. Full training uses the full configuration
in `config/training.json`. Benchmark outputs must use their own results directory and
must never be accepted as full-training outputs.

Future workflow rules will reuse completed training only when data, configuration,
code and environment match their recorded provenance. A fresh checkout without model
artifacts still requires training. A release-checkpoint route will reproduce evaluation
and reporting, explicitly distinguished from retraining.

The smoke-test, reproduce and reproduce-full tasks are planned, not implemented yet.
