# Sources, citations and licenses

## Benchmark papers

1. Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., and Ni, B.
   (2023). MedMNIST v2—A large-scale lightweight benchmark for 2D and 3D biomedical
   image classification. Scientific Data 10, 41.
   https://doi.org/10.1038/s41597-022-01721-8
2. Yang, J., Shi, R., and Ni, B. (2021). MedMNIST Classification Decathlon:
   A Lightweight AutoML Benchmark for Medical Image Analysis. IEEE ISBI, 191–195.
   https://doi.org/10.1109/ISBI48211.2021.9434062

## Original blood-cell source

Acevedo, A., Merino, A., Alférez, S., Molina, Á., Boldú, L., and Rodellar, J.
(2020). A dataset for microscopic peripheral blood cell images for development
of automatic recognition systems. Mendeley Data, version 1.
https://doi.org/10.17632/snkd93bnjr.1

Associated paper: Acevedo et al. (2020), A dataset of microscopic peripheral
blood cell images for development of automatic recognition systems.
https://pmc.ncbi.nlm.nih.gov/articles/PMC7182702/

This project downloads the standardized BloodMNIST derivative, not the original
full-resolution image collection. Dataset preparation and official splits are
attributed to the MedMNIST authors; this project did not create the images.

## Exact downloaded releases

- Yang et al. (2024), MedMNIST+ dataset record, version 3.0:
  https://doi.org/10.5281/zenodo.10519652
  Only bloodmnist.npz at 28×28 is used. MD5:
  7053d0359d879ad8a5505303e11de1dc. Official split sizes are 11,959/1,712/3,421.
- Yang, J., and Shi, R. (2023), Model weights and predictions for reproducible
  benchmarking experiments in MedMNIST v2, version v1:
  https://doi.org/10.5281/zenodo.7782114
  Archive weights_bloodmnist.zip; MD5 e49ce8a3502481309eb21f193d8c2f77.
  Selected files: resnet18_28_1.pth, resnet18_28_2.pth, resnet18_28_3.pth.

BloodMNIST and this checkpoint record are CC BY 4.0:
https://creativecommons.org/licenses/by/4.0/
Downloaded bytes are preserved; the analysis normalizes pixels at inference
time and produces new predictions, metrics and figures. No changed image or
checkpoint archive is redistributed by the Git repository.

## Model implementation

Repository: https://github.com/MedMNIST/experiments
Pinned commit: 70b6b3a7ad7afddff1df2a3b735235830fbdb142
Original path: MedMNIST2D/models.py.
Vendored path: scripts/vendor/medmnist_models.py.
License: Apache-2.0, preserved in scripts/vendor/MedMNIST-LICENSE.txt.

The model header credits kuangliu/pytorch-cifar. Its MIT notice, copyright
2017 liukuang, is included in scripts/vendor/pytorch-cifar-LICENSE.txt:
https://github.com/kuangliu/pytorch-cifar/blob/master/LICENSE
The header does not identify the exact ancestral revision.

Only LF line-ending normalization was applied to the vendored MedMNIST file;
metadata/model-source.json records original and normalized hashes. Adding the
ancestral license notice does not modify the model source. Do not replace this
small-image ResNet-18 with a default ImageNet architecture.

## Project citation

Use CITATION.cff to cite Daria Khardikova's reproduction software. Include the
Git commit or release tag used when reporting results. No project DOI, ORCID,
release date or released version is invented; add them only when assigned.
Sources and license links were reviewed on 2026-11-29.
