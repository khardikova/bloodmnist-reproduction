# Notebooks

`01-explore-bloodmnist.ipynb` audits the official splits, displays training examples,
and saves class-balance figures and provenance.

From the project root, run `pixi run explore-run` to execute it from a fresh kernel.
The executed copy is saved in `results/notebooks/`; generated figures and tables
also go under `results/`, which is excluded from Git.

Run `pixi run explore` to open JupyterLab. Copy the localhost URL printed in the
terminal into your Windows browser if needed. Open the executed copy under
`results/notebooks/` to inspect the saved results, or open the source under
`notebooks/` to edit and run cells interactively.

Keep source notebooks free of stored outputs before committing. If you execute the
source notebook interactively, use JupyterLab's Edit > Clear Outputs of All Cells,
then save. The command-line run does not overwrite the source notebook.

The fixed seed selects the displayed training images only. It does not specify
the seeds or training protocol for the later model reproduction.
