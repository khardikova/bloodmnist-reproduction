# Project structure

| Path | Purpose | Stored in Git? |
| --- | --- | --- |
| pixi.toml / pixi.lock | Commands, dependencies and exact package builds | Yes |
| config/ | Scientific scope, preprocessing and training configurations | Yes |
| metadata/ | Sources, checksums, model revision and provenance manifests | Yes |
| scripts/ | Download, validation, evaluation, training and report helpers | Yes |
| scripts/vendor/ | Pinned upstream model and its license notices | Yes |
| notebooks/ | Exploration notebook source | Yes |
| reports/*.qmd | Executable scientific report source | Yes |
| reports/*.html | Rendered reports | No |
| workflow/Snakefile | Snakemake dependency graph | Yes |
| workflow/nextflow/ | Nextflow DSL2 workflow and local configuration | Yes |
| containers/ | Image recipe, base digest and selected validation evidence | Yes; no image archives |
| tests/ | Metric, integrity, recovery and orchestration tests | Yes |
| docs/ | Methods, operations, sources and selected evidence | Yes |
| .github/workflows/ | CI definitions | Yes |
| data/raw/ | Verified image archive and released checkpoints | No |
| data/processed/ | Reserved for derived inputs | No |
| results/ | Scientific outputs, run manifests, logs and isolated validation workspaces | No |
| .pixi/, .snakemake/, .nextflow/ | Environments and workflow bookkeeping | No |

Tiny .gitkeep files preserve otherwise empty directories. Selected JSON evidence
is copied explicitly into docs/ or containers/; generated output directories
remain ignored. CITATION.cff and THIRD_PARTY_NOTICES.md identify authorship and
license scope. Helpers in a developer's Windows outputs/ folder are installers,
not prerequisites once their installed sources have been committed here.
