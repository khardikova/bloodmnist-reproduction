# Third-party notices

The root MIT LICENSE covers original project code and documentation. It does
not replace upstream licenses, copyright notices or data attribution.

| Material | Source and license | Included notice |
| --- | --- | --- |
| Vendored small-image ResNet implementation | MedMNIST/experiments, pinned in metadata/model-source.json; Apache-2.0 | scripts/vendor/MedMNIST-LICENSE.txt and scripts/vendor/README.md |
| Attributed ancestor of the model | kuangliu/pytorch-cifar; MIT; copyright 2017 liukuang | scripts/vendor/pytorch-cifar-LICENSE.txt and the preserved model header |
| BloodMNIST standardized images | Zenodo 10519652; CC BY 4.0 | docs/sources.md |
| Released trained weights | Yang and Shi, Zenodo 7782114; CC BY 4.0 | docs/sources.md and metadata/checkpoint-source.json |

The scientific libraries and programs installed through Pixi retain their own
licenses. pixi.lock identifies exact dependency builds; root LICENSE does not
relicense those packages. Do not remove license files from distributed environments.

We retain upstream copyright and attribution. The vendored model differs only
in line endings; the original and normalized hashes are recorded. Dataset and
checkpoint binaries are downloaded separately and excluded from Git. Cite both
the MedMNIST publications and the original blood-cell source for scientific use.
