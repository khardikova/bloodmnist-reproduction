# Contributing

Use a feature branch from updated main. Make a separate meaningful commit for
each environment, implementation or validation step. Open a pull request and
merge with its commits preserved after checks pass.

Install with `pixi install --locked`. Change dependencies through Pixi and commit
both pixi.toml and pixi.lock. Do not remove --locked to hide an environment error.
Keep raw data, weights, local environments and generated reports out of Git.

For scientific changes, explain the affected inputs, protocol, outputs and
validation. Preserve official splits and class order. Use validation data for
model selection; keep test data out of tuning. Report all three released models.
Do not relax comparison tolerances just to make a failing run pass.

Run checks relevant to the change: check-project, test-evaluation, test-report,
test-workflow, test-nextflow, and the appropriate actual workflow. Training
changes also need test-training and smoke-training. Full inference, image builds,
and training are distinct from lightweight CI checks; state what actually ran.

Preserve source hashes and third-party notices. Describe intentional changes to
vendored code explicitly instead of silently replacing a checksum. Cite the
project and its upstream sources when reusing results. Follow CODE_OF_CONDUCT.md.
