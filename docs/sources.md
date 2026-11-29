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
Before release, complete citations
for MedMNIST v1, v2 and the original blood-cell dataset, as requested by the authors,
and choose a license for this project's own code. Do not apply a project code license to the images.

The official experiments repository uses a small-image ResNet implementation for 28x28.
Do not silently replace it with the default ImageNet ResNet. Pin and review the full
protocol before training. The getting-started tutorial is not the complete reproduction protocol.

## Released checkpoint source for the revised main track

- Record: https://zenodo.org/records/7782114
- Archive listing: https://zenodo.org/records/7782114/preview/weights_bloodmnist.zip?include_deleted=0
- Record license: CC BY 4.0. Credit Jiancheng Yang and Rui Shi and cite the release DOI.
- Required basenames: resnet18_28_1.pth, resnet18_28_2.pth, resnet18_28_3.pth.
- Container: weights_bloodmnist.zip; publisher MD5 e49ce8a3502481309eb21f193d8c2f77.
- Listing verified; checkpoint payloads have not yet been downloaded or loaded.

The model source is now vendored from experiments revision
70b6b3a7ad7afddff1df2a3b735235830fbdb142. Its license and attribution are included
under scripts/vendor/; see metadata/model-source.json for file hashes.
