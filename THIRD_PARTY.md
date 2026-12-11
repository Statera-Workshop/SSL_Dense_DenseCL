# Third-party code and data

| Component | Use here | License |
| --- | --- | --- |
| [solo-learn](https://github.com/vturrisi/solo-learn) | LARS (`code/ssl_train.py`, ported), CIFAR recipe values of MoCo v2+, SwAV and DINO, Sinkhorn-Knopp, MoCo queue (`code/ssl_train_ext.py`) | MIT |
| MoCo v2 (Chen et al. 2020), SwAV (Caron et al. 2020), DenseCL (Wang et al. 2021) and the Wave 1 methods | algorithms re-implemented from the papers (DenseCL without copying code) | - |
| [torchvision](https://github.com/pytorch/vision) | ResNet-18 definition | BSD-3-Clause |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) | kNN / logistic-regression probe (library calls) | BSD-3-Clause |
| [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), [EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) | glyphs of FashionLetters36 | MIT / NIST terms of use |

The weights in the Release were trained from scratch by the Working Group on FashionLetters36 only.
