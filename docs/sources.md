# Sources and attribution

- MedMNIST v2 paper: https://doi.org/10.1038/s41597-022-01721-8
- Official dataset record: https://zenodo.org/records/10519652
- Official dataset definitions: https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py
- Authors' reproduction code: https://github.com/MedMNIST/experiments
- Pixi manifest documentation: https://pixi.prefix.dev/latest/reference/pixi_manifest/

BloodMNIST 28x28 contains 17,092 RGB images in eight classes, split into
11,959 training, 1,712 validation and 3,421 test images. Download only bloodmnist.npz.
Publisher MD5: 7053d0359d879ad8a5505303e11de1dc.

The dataset is CC BY 4.0; upstream MedMNIST code is Apache 2.0.
This starter does not vendor upstream model code. Before release, complete citations
for MedMNIST v1, v2 and the original blood-cell dataset, as requested by the authors,
and choose a license for this project's own code. Do not apply a project code license to the images.

The official experiments repository uses a small-image ResNet implementation for 28x28.
Do not silently replace it with the default ImageNet ResNet. Pin and review the full
protocol before training. The getting-started tutorial is not the complete reproduction protocol.
