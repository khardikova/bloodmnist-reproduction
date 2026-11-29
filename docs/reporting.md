# Rendering the scientific report

Run `pixi run report` from the project root. The report task depends only on
`test-report`; it does not run download, evaluation, smoke-training or train-demo.
The environment includes Quarto, Jupyter, NumPy and Matplotlib, locked by Pixi.
The wrapper selects the active Pixi Python through QUARTO_PYTHON and renders
reports/bloodmnist-report.qmd. Quarto executes Python from the project root.

Required: results/released-evaluation/latest.json and its complete result directory.
Optional: results/training-demo/latest.json and its complete result directory.
If a demo pointer exists but is invalid, rendering stops rather than hiding the
problem. A missing demo is explicitly stated in the report; it never triggers
training. Smoke results are never used as research results.

The loader checks pointer locations, completion status, provenance fingerprints,
required output records and every recorded output hash. It does not require
the historical lockfile to match the current reporting lockfile: the report
describes recorded experiments and lists their original software versions.
This checks consistency with local manifests, not an independent authenticity
certificate. Do not edit checksums to hide a result mismatch.

The HTML is reports/bloodmnist-report.html and embeds its plots. Generated HTML
and results remain ignored by Git; report source, helpers, tests and environment
files are committed. `results/report/render-manifest.json` records source hashes,
selected result directories, the
rendering lockfile, Quarto/Python versions, and the rendered HTML hash.

Adding Quarto updates pixi.lock. Existing results remain readable. Explicitly
running train-demo after changing that lockfile would create a new training
fingerprint, so use report to view the completed demo. A future full reproduction
entry point will evaluate the released weights and render, without requiring
the optional training demonstration.

Validation: `pixi run test-report` tests detection of changed/missing artifacts,
incorrect provenance, escaped result pointers and smoke/demo confusion, while
allowing a new reporting environment to describe verified historical results.
The HTML should show the main comparison table, all three confusion matrices,
and (if present) the demo table and learning curves.

Quarto references:
- https://quarto.org/docs/computations/python.html
- https://quarto.org/docs/projects/quarto-projects.html
