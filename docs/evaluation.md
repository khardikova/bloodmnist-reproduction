# Released-checkpoint evaluation

Run `pixi run test-evaluation`, then `pixi run evaluate-checkpoints` in Ubuntu.
The evaluation task first verifies the images and released checkpoints through its
Pixi dependencies. It does not run training or the training benchmark.

## Scientific method

Use all 3,421 official test images in their stored order. Convert RGB uint8 pixels to
float32 using x/255, subtract 0.5 and divide by 0.5 independently in each channel.
Use the pinned small-image ResNet-18 in evaluation mode, CPU inference only,
batch size 128 and two computation threads. Load each of the three released 28x28
checkpoints strictly with PyTorch's restricted weights loader.

For each checkpoint, retain eight softmax probabilities per image. Accuracy uses the
class with the largest probability. AUC is the arithmetic mean of eight binary
one-versus-rest ROC AUC values, matching the official MedMNIST definition. The
confusion matrix uses true classes as rows and predicted classes as columns.

Report each model and the unweighted mean of their metrics. Do not ensemble
probabilities or select the best checkpoint on test performance. The sample standard
deviation (ddof=1) describes these three released runs; it is not a confidence interval
and the run identifiers are not known random seeds.

Compare with Table 3's BloodMNIST ResNet-18 (28) accuracy 0.958 and AUC 0.998. These
published numbers are rounded to three decimal places. Report numerical differences
and whether our mean rounds to the same values; do not turn scientific disagreement
into an automatic software failure or modify the protocol to force agreement.

References:
- Paper: https://doi.org/10.1038/s41597-022-01721-8
- Metric definitions reviewed: https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/evaluator.py
- Pinned training/preprocessing reference: https://github.com/MedMNIST/experiments/blob/70b6b3a7ad7afddff1df2a3b735235830fbdb142/MedMNIST2D/train_and_eval_pytorch.py

The project implements the documented metric definitions using its locked scikit-learn
version. The upstream metric link follows main and is a reference, not a downloaded
runtime dependency. Known-answer tests cover perfect predictions, ties, reversed
class columns, macro averaging with unequal class sizes, and invalid inputs.

## Outputs and reuse

Each successful evaluation has a folder under results/released-evaluation/ named by
an input/code/environment fingerprint. The latest.json file points to that folder.
It contains:
- released_run_1/2/3-predictions.npz: sample_index, y_true, y_pred and probabilities.
- released_run_1/2/3-confusion.tsv: labelled confusion matrices.
- metrics.tsv: individual runs, mean, sample SD, paper values and differences.
- summary.json: metrics, class AUC values, confusion matrices and interpretation.
- manifest.json: completion status, input/code/environment provenance and output hashes.

Files are prepared in a temporary folder and published only after all three models
finish successfully. Reuse requires complete outputs with matching hashes. A failed
new run leaves the previous successful result untouched; latest.json still describes
that earlier result, not the failed attempt. An existing result that has been edited
or damaged raises an error rather than being silently reused.

Inputs include image and checkpoint hashes, the model source, evaluation and study
configurations, checkpoint manifest, lockfile, evaluation code and software/platform
details. The output folder is generated and ignored by Git. All computation is
evaluation of released weights; it does not demonstrate independent retraining.
