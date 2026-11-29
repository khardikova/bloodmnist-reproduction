# Project status

Completed with local execution evidence:
- Git/PR history, locked Pixi environment and data checks.
- Jupyter exploration and pinned model source.
- Released-checkpoint evaluation matching the paper to three decimal places.
- Separate five-epoch training demonstration selected using validation AUC.
- Executable Quarto report with optional demo results.
- Recorded Docker/host inference comparison.
- Snakemake reproduction and independent Snakemake/Nextflow comparison.

Prepared in the documentation step:
- MIT license for original work, upstream attribution, software citation metadata.
- Reproduction/contribution instructions and a fresh-checkout verification command.

Remaining before release:
1. Run the fresh-checkout check and record its actual result.
2. Rebuild and validate the current Docker image after final source/lockfile changes.
3. Review the final report, merge documentation after CI, and select a release commit.
4. Set the actual release version/date in citation metadata, tag and publish that
   reviewed commit. Optional archival DOI only after an archive exists.

Deferred: full 100-epoch, three-seed retraining. No reproduce-full implementation
or completed full-training result is claimed.
