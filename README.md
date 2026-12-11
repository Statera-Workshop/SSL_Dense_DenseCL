# SSL_Dense_DenseCL

**DenseCL self-supervised pre-training of ResNet-18 on FashionLetters36 - PAI-SG SSL**

Part of the *Physical AI* reference series of the **Statera Working Group**. Track S (dense contrastive learning) of the Wave 3
comparison in [SSL_Wave3_FL36](https://github.com/Statera-Workshop/SSL_Wave3_FL36), next to the six Wave 1 methods
of [SSL_Wave1_FL36](https://github.com/Statera-Workshop/SSL_Wave1_FL36).

## Method

DenseCL (Wang et al. 2021), written from the paper: MoCo v2 global branch plus a dense branch (1x1 conv 512-2048-256 on the 3 x 3 layer4 map); the positive of each query cell is the key cell with the highest backbone-feature cosine, negatives from a dense queue of mean-pooled keys; loss 0.5 global + 0.5 dense, temperature 0.2, queues of 32,768, momentum 0.99, SGD lr 0.3, weight decay 1e-4.

**Common setup** (identical for the Wave 1 and Wave 3 SSL repositories; full protocol:
[SSL_Wave1_FL36](https://github.com/Statera-Workshop/SSL_Wave1_FL36), Wave 3 overview:
[SSL_Wave3_FL36](https://github.com/Statera-Workshop/SSL_Wave3_FL36)). ResNet-18 with the ImageNet stem (= the
CenterNet ResNet-18; `torchvision` keys = `CenterNet.net.*`), pre-trained on the 4,096 FashionLetters36 train images
without labels or boxes. Two 96 x 96 views per sample, each a RandomResizedCrop of one 128-256 px region of a
608 x 608 image; no horizontal flip (letters are not mirror-invariant); grayscale input x / 255 as 3 channels, no
mean / std; batch 256, warmup 10 epochs then cosine, fp32, seed 777; 1 epoch = 32,768 samples; 50 epochs on an
RTX 4070 Laptop.

**Evaluation.** Crop36 (26,716 / 6,699 object crops, 36 classes), kNN (k 20) and linear probe after re-estimating
BN statistics on the train crops (labels unused), `code/final_eval.py`.

## Results (Crop36 test)

| Backbone (50 epochs) | Crop36 kNN (BN re-est.) | linear probe top-1 | probe macro F1 | training hours |
| --- | --- | --- | --- | --- |
| **DenseCL** (this repository) | 0.757 | 0.862 | 0.860 | 0.31 |
| Wave 1 random init | 0.642 | 0.605 | - | - |
| Wave 1 SimCLR | 0.844 | 0.890 | - | - |
| Wave 1 VICReg | 0.871 | 0.905 | - | - |
| Wave 1 Barlow Twins | 0.867 | 0.896 | - | - |
| Wave 1 DINO (collapsed) | 0.708 | 0.754 | - | - |

One run (seed 777, 50 epochs): it shows that the method trains in this setting; it is not a ranking against the other
methods, whose Wave 1 references above also come from single 50-epoch runs. No CenterNet fine-tuning was run for
this backbone.

## Weights

Release `v1.0` (torchvision ResNet-18 keys, `fc` removed, SHA-256 in `SHA256SUMS.txt`):

- `ssl_densecl_e50_backbone.pth`

```python
import torch, torchvision
m = torchvision.models.resnet18(weights=None); m.fc = torch.nn.Identity()
m.load_state_dict(torch.load("ssl_densecl_e50_backbone.pth", weights_only=True))   # strict
# input: grayscale x / 255 repeated to 3 channels, no mean / std
```

## Run

```bash
export PHYSICAL_AI_ROOT=~/SSL_Wave3        # FL36 and the SSL arrays as in SSL_Wave1_FL36 (code/prep_ssl_data.py)
python code/ssl_train_ext.py --method densecl --epochs 50 --workers 8
python code/final_eval.py                  # kNN / probe with re-estimated BN (all backbones in its list)
python code/ssl_train_ext.py --method densecl --cpu-smoke --tag smoke     # 3 CPU steps
```

`code/ssl_train_ext.py` adds the Wave 3 methods to `code/ssl_train.py` (same data, views, LARS, schedule,
evaluation and checkpoints). `results/ssl/` holds the training log (with one diagnostic line per epoch), this
run's evaluation and the Wave 3 `final_eval` table. Third-party code: [THIRD_PARTY.md](THIRD_PARTY.md) (solo-learn
MIT notice in `licenses/`).
