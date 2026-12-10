# MASK-VQ-VAE

**A Mask-Aware VQ-VAE Approach for Time-Doppler Spectrogram Decomposition**

Jianpu Liu, Yang Yang, Yuan Cao, and Beichen Li

[IET International Radar Conference (IRC 2025) paper](https://doi.org/10.1049/icp.2026.1786)

MASK-VQ-VAE separates an overlapping radar time–Doppler spectrogram into two single-person components. It uses a motion-aware mask to guide feature encoding, a shared vector-quantization codebook, and two decoders to reconstruct the individual signatures.

## Method

![MASK-VQ-VAE architecture with mask guidance, vector quantization, and two output decoders](assets/architecture.png)

The mask-guided module combines a hard mask derived in HSV space with a learnable mask. The encoder takes the original spectrogram and the resulting mask. The model quantizes two latent branches and decodes them separately.

## Results

![An overlapping spectrogram, two components recovered by each method, and corresponding ground truth](assets/qualitative-results.png)

Qualitative comparison from the IRC 2025 poster. The left column is the input mixture. The two rows show the separated components, with the ground truth at the right.

The following scores are from Table 2 of the paper on the simulated two-person radar dataset. ACC measures classification accuracy on the separated components.

| Method | ACC ↑ | SSIM ↑ | PSNR (dB) ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: |
| pix2pix | 0.6743 | 0.7656 | 21.0929 | 0.0696 |
| DeepDecomp | 0.6609 | 0.8796 | 21.4042 | 0.0446 |
| VQ-VAE | 0.9939 | 0.9067 | 25.4506 | 0.0359 |
| **MASK-VQ-VAE** | **0.9968** | **0.9157** | **26.1573** | **0.0278** |

## Setup

Run commands from the repository root. The default configuration uses `cuda:0`. Install a [PyTorch and torchvision build](https://pytorch.org/get-started/locally/) appropriate for your system, then install the remaining dependencies.

```bash
git clone https://github.com/liujianpu/MASK-VQ-VAE.git
cd MASK-VQ-VAE
python -m pip install torchmetrics piq numpy scipy pillow tqdm opencv-python
```

### Prepare the data

The paper simulates radar echoes from CMU motion-capture sequences and combines two subjects to form overlapping time–Doppler inputs. The training and evaluation scripts expect RGB spectrogram images in the following layout. Point `--data_path` at the directory containing `radar2`.

```text
data/
└── radar2/
    ├── train/
    │   ├── single/<action-id>/<source>_angle<view>.png
    │   └── mix/<pair-group>/<source1>-<source2>_angle<view>.png
    └── test/
        ├── single/<action-id>/<source>_angle<view>.png
        └── mix/<pair-group>/<source1>-<source2>_angle<view>.png
```

Use the class folders defined for `radar2` in [`libs/data.py`](libs/data.py). For each mixture, the loader derives both source filenames from its name. Use matching angle suffixes and extensions in `single/` and `mix/`.

### Train

```bash
python main.py --phase train --dataset radar2 --data_path ../data
```

Model settings are in [`model/Mask_VQ_VAE/model_cfgs.py`](model/Mask_VQ_VAE/model_cfgs.py), and optimization settings are in [`cfgs/optim_cfg.py`](cfgs/optim_cfg.py). The training code writes `model_best.pth` and `model_final.pth` under its run directory in `../output_ljp` by default.

### Evaluate

In [`cfgs/global_cfg.py`](cfgs/global_cfg.py), set `weight_cfgs['load_weight']` to `True` and `weight_cfgs['weight_loadpath']` to a MASK-VQ-VAE checkpoint, for example a `model_best.pth` produced by training. Evaluation uses the classifier checkpoints in [`libs/metric_addition/`](libs/metric_addition/). The simulated dataset and a trained decomposition checkpoint must be supplied separately.

```bash
python main.py --phase test --dataset radar2 --data_path ../data
```

## Citation

```bibtex
@inproceedings{liu2026maskvqvae,
  author    = {Liu, Jianpu and Yang, Yang and Cao, Yuan and Li, Beichen},
  title     = {{MASK-VQ-VAE}: A Mask-Aware {VQ-VAE} Approach for Time-Doppler Spectrogram Decomposition},
  booktitle = {IET International Radar Conference (IRC 2025)},
  year      = {2026},
  pages     = {5112--5117},
  publisher = {Institution of Engineering and Technology},
  doi       = {10.1049/icp.2026.1786}
}
```

The conference took place in 2025. The proceedings article was published in 2026.

For implementation questions, email Jianpu Liu at [liujianpu@tju.edu.cn](mailto:liujianpu@tju.edu.cn).
