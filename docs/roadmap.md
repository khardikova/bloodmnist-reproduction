# Project checkpoints

1. Create the LTEE-style folders, initialize Git on main, and install a minimal Pixi environment.
   Verify data and commit the generated pixi.lock and metadata/data.sha256.
2. Create the GitHub repository and simple CI validation. Use one feature branch and PR per later checkpoint;
   merge each before starting the next from updated main.
3. Explore images and class balance in Jupyter using the official train/validation/test splits.
   Keep test data out of model tuning.
4. Pin the authors' experiment code to a commit. Record the small-image ResNet-18 architecture,
   normalization, optimizer, schedule, epochs, batch size and best-validation checkpoint rule.
   Preserve upstream licensing for any reused code. Record any changes from the original environment.
5. Implement scripts and time a short CPU training trial, recording elapsed time and peak memory.
   Choose a practical full-run schedule from the measured cost. Smoke tests are not research results.
6. Run repeated seeded experiments. Save configuration, versions, seeds, predictions and metrics.
   Compare accuracy and multiclass AUC to the paper, documenting variation rather than promising exact equality.
7. Build an executable Quarto report with methods, class balance, learning curves, confusion matrix and comparison.
8. Package the locked software in Docker. Verify the same small evaluation inside and outside the container.
9. Add Snakemake around the tested scripts: download -> validate -> train -> evaluate -> report.
10. Add Nextflow around the same scripts. Compare outputs using a fixed checkpoint and inputs;
    separately trained neural networks need not be byte-identical across environments.
11. Complete README, CITATION.cff, code license, contributor instructions and provenance.
    Test reproduction in a fresh checkout. Create a release and optionally archive it on Zenodo.

Folder roles:
- data/raw: immutable downloaded inputs; data/processed: derived inputs.
- metadata: data source URLs, checksums and manifests.
- scripts: reusable analysis commands; config: experiment settings.
- notebooks: exploration; reports: Quarto sources; results: generated outputs.
- workflow: Snakemake and Nextflow; containers: Docker recipes and image documentation.
- docs: protocol, sources and reproduction instructions; envs: additional environment documentation.
- .github/workflows: automated checks.

The starter creates empty placeholders only for future stages. It does not claim these stages already work.
