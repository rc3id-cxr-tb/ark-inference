# ark-inference

Multi-label chest X-ray inference with the Ark+ Swin-Large 768 checkpoint (Ma et al., Nature 2025). An image goes in as RGB at 768x768, and the sigmoid probabilities of one output head come out as a CSV row.

## Requirements

| Item | Detail |
| --- | --- |
| Python | 3.10 or 3.11 |
| Package manager | [uv](https://docs.astral.sh/uv/) |
| Weights | `Ark6_swinLarge768_ep50.pth.tar`, 2,473,203,242 bytes. The Ark authors give it out through a request form: https://forms.gle/qkoDGXNiKRPTDdCe8 |
| Disk | about 4 GB for the environment (PyTorch cu126 build), 2.4 GB for the weights |
| GPU | NVIDIA GPU recommended. Peak GPU memory was 818 MiB at fp16 and batch size 1 on an RTX 4050 Laptop (6 GB). The CPU fallback was not tested. |

The weights file is used as it is. Do not unzip it.

## Setup

```bash
git clone https://github.com/rc3id-cxr-tb/ark-inference
cd ark-inference
uv sync
```

## Usage

```bash
uv run ark-predict --images <image file, folder or parquet shard> --output results.csv --checkpoint <path to Ark6_swinLarge768_ep50.pth.tar> --head chexpert
```

| Option | Meaning |
| --- | --- |
| `--images` | a PNG or JPEG file, a folder of them, or a parquet shard with `image_id` and `image` columns |
| `--output` | output CSV. An existing file is continued, images already in it are skipped. |
| `--checkpoint` | weights file. Without it the path in `configs/default.yaml` is used. |
| `--head` | head name from the config. Default `chexpert`. |
| `--config` | config file. Default `configs/default.yaml`. |
| `--log` | log file. Default next to the CSV. |
| `--limit` | process only the first N images not yet done |

The CSV has one row per image: the image path (or `image_id` for a parquet shard), then one probability per label of the chosen head. No threshold is applied.

## Heads

The checkpoint holds six output heads. Names and label lists are in `configs/default.yaml`.

| Head name | Index | Dataset | Labels |
| --- | --- | --- | --- |
| mimic | 0 | MIMIC-CXR | 14 |
| chexpert | 1 | CheXpert | 14 |
| chestxray14 | 2 | ChestX-ray14 | 14 |
| rsna | 3 | RSNA Pneumonia | 3 |
| vindr | 4 | VinDr-CXR | 6 |
| shenzhen | 5 | Shenzhen | 1 |

## Preprocessing

| Step | Value |
| --- | --- |
| Color | converted to RGB, a grayscale image is copied into 3 channels |
| Size | resized to 768x768 |
| Scale | divided by 255 |
| Normalization | ImageNet mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225) |
| Precision | fp16 on GPU, batch size 1 (`configs/default.yaml`) |

## Evaluation

For the ChestX-ray14 head against the official ChestX-ray14 test list:

```bash
uv run ark-evaluate --predictions results.csv --lists-dir <folder with Xray14_test_official.txt> --output metrics.json
```

`ark-evaluate` writes per-label AUC, precision, recall and F1, and the mean AUC and macro F1 at the threshold in the config (0.5). `check-shard` checks a ChestX-ray14 parquet shard against the official train, val and test lists. Both need the split lists `Xray14_train_official.txt`, `Xray14_val_official.txt` and `Xray14_test_official.txt`, which are in the [Ark repository](https://github.com/jlianglab/Ark) under `Ark_Plus/dataset/ChestX-ray14`.

## Reference result

ChestX-ray14 head on 2,560 images of the NIH ChestX-ray14 official test split (shard `test-00000-of-00010` of `timm/nih-chest-xray-14`, JPEG, 162 patients):

| Item | Value |
| --- | --- |
| Mean AUC over 14 labels | 0.8144 |
| Macro F1 at threshold 0.5 | 0.1715 |
| Time for all images | 525.8 s, 205.4 ms per image, RTX 4050 Laptop, fp16, batch size 1 |

## Attribution

The model and weights are from the Ark+ authors: Ma D, Pang J, Gotway MB, Liang J. A fully open AI foundation model applied to chest radiography. Nature 643, 488-498 (2025). The model class in `src/ark_inference/model.py` is adapted from https://github.com/jlianglab/Ark (`Ark_Plus/Pretraining/models.py`), released under the ASU GitHub Project License.
