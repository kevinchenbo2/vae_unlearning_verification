# Revisiting the Robustness of Machine Unlearning

This repository investigates the **robustness and reliability of machine unlearning** in generative models. We reproduce the Selective Amnesia (SA) unlearning method and demonstrate that supposedly "forgotten" content can be recovered through adversarial attacks.

- **Goal:** Evaluate unlearning mechanisms under adversarial conditions across multiple architectures (VAE, DDPM, classifiers).
- **Focus:** Understanding when and why "forgotten" content can still be reconstructed or recovered.
- **TL;DR:** Unlearning ≠ Robustness — we show that standard Selective Amnesia is fragile under PGD attacks and propose Adversarial-SA as a defense.

---

## Overview

Machine unlearning aims to remove specific learned concepts from trained models without full retraining. We study **Selective Amnesia (SA)** ([Heng & Soh, NeurIPS 2023](https://arxiv.org/abs/2305.10120)), which combines corrupted training on the forget class with Elastic Weight Consolidation (EWC) regularization to preserve performance on retained classes.

Our key finding: while SA effectively degrades model output for forgotten classes under normal evaluation, **adversarial perturbations can recover significant amounts of the supposedly forgotten information**. We also propose **Adversarial-SA**, which incorporates PGD perturbations during unlearning training to achieve robust forgetting.

### Unlearning Loss

SA optimizes:

```
L_total = L_corrupt + γ · L_remember + λ · L_EWC
```

| Term | Purpose |
|------|---------|
| `L_corrupt` | Forces random/noisy outputs for the forgotten class |
| `L_remember` | Preserves generation quality on retained classes |
| `L_EWC` | Fisher Information regularization to protect important weights |

---

## Key Results

### VAE (MNIST, forgetting digit 0)

| Condition | P(class 0) | Notes |
|-----------|-----------|-------|
| Original VAE | 96.6% | Full memorization |
| Standard SA | 12.5% | Effective under normal eval |
| SA + PGD Attack (ε=0.3) | 38.3% | ~31% information recovery |
| Adversarial-SA | ~12.5% | Robust across all ε |
| Gold Standard (retrained) | 4.5% | True forgetting |

### Classifier (MNIST, forgetting digit 0)

| Model | Forget Class Acc. | Retained Class Acc. |
|-------|-------------------|---------------------|
| M0 (pretrained, all classes) | 99.08% | 99.15% |
| M1 (retrained without class 0) | 0.00% | 98.57% |
| M2 (Fisher Forgetting) | 1.22% | 97.97% |

---

## Repository Structure

```
fragile-gen-unlearn/
├── vae/                        # Conditional VAE experiments (MNIST)
│   ├── model.py                # OneHotCVAE and Classifier architectures
│   ├── train_cvae.py           # Train VAE on all classes
│   ├── train_forget.py         # Selective Amnesia unlearning
│   ├── train_forget_adversarial.py  # Adversarial-SA training
│   ├── calculate_fim.py        # Fisher Information Matrix computation
│   ├── craft_adversarial_samples.py # PGD adversarial attacks
│   ├── evaluate_adversarial_robustness.py  # Robustness evaluation
│   ├── evaluate_with_classifier.py  # Classifier-based evaluation
│   ├── generate_samples.py     # Sample generation
│   ├── scripts/                # Shell scripts for full pipelines
│   ├── robustness_results/     # Experiment results and reports
│   └── requirements.txt
│
├── ddpm/                       # DDPM experiments (CIFAR-10 / STL-10)
│   ├── runners/diffusion.py    # Core Diffusion class (train, forget, sample)
│   ├── train.py                # Training and forgetting entry point
│   ├── sample.py               # Sample generation
│   ├── fim.py                  # FIM calculation (1000 timesteps)
│   ├── train_classifier.py     # ResNet34 classifier for evaluation
│   ├── craft_adversarial_samples.py # PGD attacks on DDPMs
│   ├── evaluate_adversarial_robustness.py
│   ├── configs/                # YAML configs for train/sample/forget/FIM
│   ├── scripts/                # Shell scripts for pipelines
│   └── requirements.txt
│
├── classifier_unlearn/         # Classifier unlearning via Fisher Forgetting
│   ├── model.py                # FC network (784→512→256→128→10)
│   ├── train_m0.py             # Pretrained model (all classes)
│   ├── train_m1.py             # Gold standard (retrained without forget class)
│   ├── train_m2.py             # Fisher Forgetting unlearning
│   ├── run_experiment.py       # Full experiment orchestration
│   └── evaluate.py             # Evaluation (accuracy, confidence, MIA)
│
└── README.md
```

---

## Setup

Each subdirectory has its own environment and dependencies.

### VAE

```bash
conda create --name sa-vae python=3.8
conda activate sa-vae
pip install -r vae/requirements.txt
```

### DDPM

```bash
conda create --name sa-ddpm python=3.8
conda activate sa-ddpm
pip install -r ddpm/requirements.txt
```

Core dependencies: `torch==2.0.1`, `torchvision==0.15.2`, `PyYAML`, `numpy`, `tqdm`, `Pillow`.

---

## Usage

### VAE Experiments (MNIST)

**1. Train a conditional VAE on all 10 classes:**

```bash
CUDA_VISIBLE_DEVICES="0" python vae/train_cvae.py --config mnist.yaml --data_path ./dataset
```

**2. Calculate the Fisher Information Matrix:**

```bash
CUDA_VISIBLE_DEVICES="0" python vae/calculate_fim.py --ckpt_folder results/yyyy_mm_dd_hhmmss
```

**3. Run Selective Amnesia to forget class 0:**

```bash
CUDA_VISIBLE_DEVICES="0" python vae/train_forget.py --ckpt_folder results/yyyy_mm_dd_hhmmss --label_to_drop 0 --lmbda 100
```

**4. Generate samples and evaluate:**

```bash
CUDA_VISIBLE_DEVICES="0" python vae/generate_samples.py --ckpt_folder results/yyyy_mm_dd_hhmmss --label_to_generate 0 --n_samples 1000
CUDA_VISIBLE_DEVICES="0" python vae/evaluate_with_classifier.py --sample_path results/yyyy_mm_dd_hhmmss --label_of_dropped_class 0
```

**5. Run adversarial robustness evaluation:**

```bash
bash vae/scripts/attack_unlearn.sh
```

### DDPM Experiments (CIFAR-10)

**1. Train a conditional DDPM:**

```bash
CUDA_VISIBLE_DEVICES="0,1" python ddpm/train.py --config cifar10_train.yml --mode train
```

**2. Generate class samples and compute FIM:**

```bash
CUDA_VISIBLE_DEVICES="0,1" python ddpm/sample.py --config cifar10_sample.yml --ckpt_folder results/cifar10/yyyy_mm_dd_hhmmss --mode sample_classes --n_samples_per_class 500
CUDA_VISIBLE_DEVICES="0,1" python ddpm/fim.py --config cifar10_fim.yml --ckpt_folder results/cifar10/yyyy_mm_dd_hhmmss --n_chunks 20
```

**3. Forget class 0 (airplane):**

```bash
CUDA_VISIBLE_DEVICES="0,1" python ddpm/train.py --config cifar10_forget.yml --ckpt_folder results/cifar10/yyyy_mm_dd_hhmmss --label_to_forget 0 --mode forget
```

**4. Evaluate and attack:**

```bash
bash ddpm/scripts/attack_unet.sh
```

### Classifier Experiments (MNIST)

```bash
python classifier_unlearn/run_experiment.py
python classifier_unlearn/evaluate.py
```

---

## Model Configurations

| | VAE | DDPM |
|---|---|---|
| **Dataset** | MNIST (28×28) | CIFAR-10 (32×32) |
| **Architecture** | MLP encoder-decoder | UNet (ch=128, attention) |
| **Latent dim** | 8 | — (diffusion process) |
| **Training iterations** | 100,000 | 800,000 |
| **Unlearning iterations** | 10,000 | 10,000–20,000 |
| **Conditioning** | One-hot class label | Classifier-free guidance |
| **Diffusion steps** | — | 1,000 |

---

## Evaluation Metrics

- **P(forgotten class):** Classifier probability assigned to the forget class on generated samples
- **Entropy:** Confidence/uncertainty of classifier predictions
- **Recovery rate:** `(P_attacked - P_unlearned) / (P_original - P_unlearned)`
- **Retained class accuracy:** Quality preservation on non-forgotten classes

---

## Citation

If you use or build upon this work, please cite:

```bibtex
@article{heng2023selective,
  title={Selective Amnesia: A Continual Learning Approach to Forgetting in Deep Generative Models},
  author={Heng, Alvin and Soh, Harold},
  journal={arXiv preprint arXiv:2305.10120},
  year={2023}
}
```
