<div align="left">

# Revisiting the Robustness of Machine Unlearning

This repository explores the robustness and reliability of **machine unlearning** in generative models—revisiting how existing methods handle adversarial or unexpected scenarios.

- **Goal:** Evaluate the effectiveness of unlearning mechanisms under adversarial conditions and measure their stability across architectures (VAE, DDPM, Text-to-Image, GAN, etc.).
- **Focus:** Understanding when and why “forgotten” content can still be reconstructed or recovered.
- **TL;DR:** Unlearning ≠ Robustness — we study the limits of selective forgetting in generative models.

---

### 🔍 Unlearning Methods

#### [NeurIPS 2023] Selective Amnesia: A Continual Learning Approach for Forgetting in Deep Generative Models
**Reference implementation and reproduction results.**

<p align="center">
  <img src="./assets/main_fig.png" width="70%">
  <br/>
  <span><b>Figure 1:</b> Qualitative results of <i>Selective Amnesia (SA)</i>.  
  SA can be applied across modalities — from forgetting textual prompts (e.g., specific identities or nudity) in text-to-image models to discrete classes in VAEs and diffusion models (DDPMs).</span>
</p>

---

#### [CVPR 2024] Generative Unlearning for Any Identity
*To be updated.*

---

### ⚙️ Instructions

Please see the detailed setup and execution instructions inside the following directories:

```text
  |___ ddpm/   # diffusion model
  |___ vae/    # variational autoencoder
```
Each folder contains its own `README.md` describing:
- Environment setup (conda / requirements.txt)

- Pretrained checkpoint loading

- Running unlearning or adversarial robustness experiments

- Visualization and logging

### 📘 Citation

If you use or build upon this work, please cite:

```bibtex
@article{heng2023selective,
  title={Selective Amnesia: A Continual Learning Approach to Forgetting in Deep Generative Models},
  author={Heng, Alvin and Soh, Harold},
  journal={arXiv preprint arXiv:2305.10120},
  year={2023}
}
@inproceedings{seo2024generative,
    author    = {Seo, Juwon and Lee, Sung-Hoon and Lee, Tae-Young and Moon, Seungjun and Park, Gyeong-Moon},
    title     = {Generative Unlearning for Any Identity},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2024},
    pages     = {9151-9161}
}
```
