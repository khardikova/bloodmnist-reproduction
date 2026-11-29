# Project roadmap

## Completed foundations

1. Project structure, Git repository, locked Pixi environment and data checksums.
2. GitHub Actions validation of the environment and official data splits.
3. Executable Jupyter exploration, figures and data provenance.
4. Training specification, CPU environment, pinned reference model and bounded timing test.

## Current scope checkpoint

Record the CPU timing evidence and adopt three distinct tracks: released-checkpoint
evaluation (main), five-epoch training demo (optional execution), and full retraining
(deferred). Preserve config/training.json for the full experiment; add a separate
config/training-demo.json. Do not retroactively describe the timing test as full training.

## Next work, in order

5. Obtain the three ResNet-18 28x28 checkpoints from the official archive. Record the
   archive checksum, selected member paths and local checkpoint SHA256 values. Check
   download size and extraction options before fetching; inspect state-dictionary
   compatibility with the pinned model. Do not choose the best run by test performance.
6. Implement inference and evaluation. Use the official test order and preprocessing;
   save class probabilities, accuracy, macro one-versus-rest AUC, confusion matrices
   and provenance. Report all three released runs and their mean against the paper.
7. Implement and validate a small training smoke test, then the five-epoch demo with
   seed 0 and full training/validation splits. Select its checkpoint by validation AUC.
   Preserve the original scheduler milestones, so no decay occurs in its first five
   epochs. Label all demo results separately and never present them as full reproduction.
8. Build a Quarto report separating published values, our released-checkpoint
   evaluation, optional demo results and deferred full retraining. Make the report
   executable when demo results are absent.
9. Package the locked environment with Docker and compare fixed-checkpoint predictions.
10. Add Snakemake and Nextflow around the same tested scripts. Default reproduction
    runs evaluation and reporting without training. Compare workflows using identical
    checkpoints, inputs and declared numerical tolerances.
11. Extend CI with meaningful smoke checks and notebook/report validation. Complete
    README, CITATION.cff, licenses and contributor documentation; verify a fresh
    checkout and create a release.
12. If time or suitable compute becomes available, implement/run the explicit
    100-epoch, three-seed full-retraining route and report it separately.

Use one meaningful commit per step, and merge completed feature branches with their
individual commits preserved. The current training-setup branch can include the
timing-based scope decision before its pull request is merged.
