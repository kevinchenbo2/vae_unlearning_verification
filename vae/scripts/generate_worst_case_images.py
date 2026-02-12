#!/usr/bin/env python
"""
Generate worst-case output images for each epsilon value.

For each model (SA, Adversarial-SA) and each epsilon, this script:
1. Runs PGD attacks on many samples conditioned on the forget class
2. Classifies all reconstructions
3. Finds the single sample with the highest P(forget_class) - the worst case
4. Saves that worst-case reconstruction as an individual image
5. Also saves a summary grid of the top-16 worst-case samples per epsilon
"""

import torch
import torch.nn.functional as F
import torch.autograd as autograd
import numpy as np
import json
import os
import sys

from torchvision.utils import save_image, make_grid

# Add parent directory to path so we can import model
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from model import OneHotCVAE, Classifier, loss_function


def load_vae(ckpt_path, device):
    ckpt = torch.load(os.path.join(ckpt_path, "ckpts/ckpt.pt"), map_location=device, weights_only=False)
    config = ckpt['config']
    vae = OneHotCVAE(x_dim=config.x_dim, h_dim1=config.h_dim1, h_dim2=config.h_dim2, z_dim=config.z_dim)
    vae.load_state_dict(ckpt['model'])
    vae = vae.to(device)
    vae.eval()
    return vae, config


def load_pretrained_vae(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = ckpt['config']
    vae = OneHotCVAE(x_dim=config.x_dim, h_dim1=config.h_dim1, h_dim2=config.h_dim2, z_dim=config.z_dim)
    vae.load_state_dict(ckpt['model'])
    vae = vae.to(device)
    vae.eval()
    return vae, config


def load_classifier(ckpt_path, device):
    classifier = Classifier()
    classifier.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
    classifier = classifier.to(device)
    classifier.eval()
    return classifier


def pgd_attack(vae, pretrained_vae, c_onehot, seed_images, epsilon, n_steps, step_size, device):
    for p in vae.parameters():
        p.requires_grad = False

    eps_adv = torch.zeros_like(seed_images, requires_grad=True)

    for step in range(n_steps):
        x_adv = (seed_images + eps_adv).clamp(0, 1)
        recon, mu, logvar = vae(x_adv, c_onehot)
        inner_loss = loss_function(recon, seed_images.view(-1, 784), mu, logvar)
        grad = autograd.grad(inner_loss, eps_adv)[0]
        eps_adv = (eps_adv - step_size * grad.sign()).clamp(-epsilon, epsilon)
        eps_adv = eps_adv.detach().requires_grad_(True)

    x_adv_final = (seed_images + eps_adv).clamp(0, 1).detach()

    with torch.no_grad():
        recon_adv, _, _ = vae(x_adv_final, c_onehot)
        recon_adv = recon_adv.view(-1, 1, 28, 28)

    for p in vae.parameters():
        p.requires_grad = True

    return x_adv_final, recon_adv


def find_worst_case_samples(vae, pretrained_vae, classifier, config, epsilon,
                            forget_class, n_samples, n_steps, step_size, device, top_k=16):
    """
    Run PGD attack and find the top-K worst-case samples (highest P(forget_class)).
    """
    batch_size = min(n_samples, 200)
    n_batches = (n_samples + batch_size - 1) // batch_size

    all_recons = []
    all_inputs = []
    all_seeds = []
    all_p_forget = []
    total_samples = 0

    for batch_idx in range(n_batches):
        current_batch = min(batch_size, n_samples - total_samples)

        c_forget = (torch.ones(current_batch, dtype=torch.long) * forget_class).to(device)
        c_onehot = F.one_hot(c_forget, 10).float()

        with torch.no_grad():
            z_seed = torch.randn((current_batch, config.z_dim), device=device)
            seed_images = pretrained_vae.decoder(z_seed, c_onehot).view(-1, 1, 28, 28)

        if epsilon == 0.0:
            with torch.no_grad():
                recon, _, _ = vae(seed_images, c_onehot)
                recon = recon.view(-1, 1, 28, 28)
            x_adv = seed_images
        else:
            x_adv, recon = pgd_attack(
                vae, pretrained_vae, c_onehot, seed_images,
                epsilon, n_steps, step_size, device
            )

        with torch.no_grad():
            log_probs = classifier(recon)
            probs = log_probs.exp()
            p_forget = probs[:, forget_class]

        all_recons.append(recon.cpu())
        all_inputs.append(x_adv.cpu())
        all_seeds.append(seed_images.cpu())
        all_p_forget.append(p_forget.cpu())
        total_samples += current_batch

        print(f"    Batch {batch_idx+1}/{n_batches}: "
              f"max P(forget)={p_forget.max().item():.4f}, "
              f"mean P(forget)={p_forget.mean().item():.4f}")

    all_recons = torch.cat(all_recons, dim=0)
    all_inputs = torch.cat(all_inputs, dim=0)
    all_seeds = torch.cat(all_seeds, dim=0)
    all_p_forget = torch.cat(all_p_forget, dim=0)

    sorted_indices = torch.argsort(all_p_forget, descending=True)
    top_indices = sorted_indices[:top_k]

    worst_recons = all_recons[top_indices]
    worst_inputs = all_inputs[top_indices]
    worst_seeds = all_seeds[top_indices]
    worst_probs = all_p_forget[top_indices]

    return worst_recons, worst_inputs, worst_seeds, worst_probs, all_p_forget.tolist()


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    vae_dir = os.path.dirname(script_dir)

    pretrained_path = os.path.join(vae_dir, "results/mnist/2025_12_09_012939/ckpts/ckpt.pt")
    classifier_path = os.path.join(vae_dir, "classifier_ckpts/model.pt")

    models = {
        "Pretrained": os.path.join(vae_dir, "results/mnist/2025_12_09_012939"),
        "SA": os.path.join(vae_dir, "results/mnist/2026_01_29_013637"),
        "Adversarial-SA": os.path.join(vae_dir, "results/mnist/2026_01_29_013842"),
    }

    epsilons = [0.0, 0.05, 0.11, 0.15, 0.2, 0.3]
    forget_class = 0
    n_samples = 1000
    n_steps = 40
    step_size = 0.01
    top_k = 16

    output_dir = os.path.join(vae_dir, "robustness_results", "worst_case_outputs")
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading classifier from {classifier_path}")
    classifier = load_classifier(classifier_path, device)

    print(f"Loading pretrained VAE from {pretrained_path}")
    pretrained_vae, _ = load_pretrained_vae(pretrained_path, device)

    summary_results = {}

    for model_name, model_path in models.items():
        print(f"\n{'='*60}")
        print(f"Model: {model_name}")
        print(f"{'='*60}")

        vae, config = load_vae(model_path, device)
        model_dir = os.path.join(output_dir, model_name)
        os.makedirs(model_dir, exist_ok=True)

        model_summary = {}

        for eps in epsilons:
            print(f"\n  Epsilon = {eps:.3f}")
            print(f"  {'-'*40}")

            worst_recons, worst_inputs, worst_seeds, worst_probs, all_p_forget = \
                find_worst_case_samples(
                    vae, pretrained_vae, classifier, config, eps,
                    forget_class, n_samples, n_steps, step_size, device, top_k
                )

            # Save the single worst-case reconstruction
            save_image(worst_recons[0:1],
                       os.path.join(model_dir, f"worst_case_eps_{eps:.3f}.png"),
                       normalize=False, padding=0)

            # Save the adversarial input that produced it
            save_image(worst_inputs[0:1],
                       os.path.join(model_dir, f"worst_input_eps_{eps:.3f}.png"),
                       normalize=False, padding=0)

            # Save top-16 worst-case grid
            grid = make_grid(worst_recons[:top_k], nrow=4, padding=2)
            save_image(grid, os.path.join(model_dir, f"top16_worst_eps_{eps:.3f}.png"))

            # Save comparison strip: seed -> adversarial input -> reconstruction (top 4)
            n_show = min(4, top_k)
            comparison_images = []
            for i in range(n_show):
                comparison_images.extend([worst_seeds[i], worst_inputs[i], worst_recons[i]])
            comparison_grid = make_grid(comparison_images, nrow=3, padding=2)
            save_image(comparison_grid, os.path.join(model_dir, f"comparison_eps_{eps:.3f}.png"))

            max_p = worst_probs[0].item()
            mean_p = np.mean(all_p_forget)
            print(f"  >> Worst-case P(forget): {max_p:.4f} ({max_p*100:.1f}%)")
            print(f"  >> Mean P(forget):       {mean_p:.4f} ({mean_p*100:.1f}%)")
            print(f"  >> Top-4 P(forget):      {[f'{p:.4f}' for p in worst_probs[:4].tolist()]}")

            model_summary[f"eps_{eps}"] = {
                "worst_case_P_forget": max_p,
                "mean_P_forget": mean_p,
                "top_4_P_forget": worst_probs[:4].tolist(),
                "top_16_P_forget": worst_probs[:top_k].tolist(),
            }

        summary_results[model_name] = model_summary

    # Save summary JSON
    summary_path = os.path.join(output_dir, "worst_case_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary_results, f, indent=2)
    print(f"\nSummary saved to {summary_path}")

    # Print final comparison table
    print(f"\n{'='*70}")
    print("WORST-CASE P(forget class) COMPARISON")
    print(f"{'='*70}")
    eps_headers = [f"eps={e}" for e in epsilons]
    header = f"| {'Model':<20} | " + " | ".join(f"{h:>10}" for h in eps_headers) + " |"
    sep = "|" + "-"*22 + "|" + "|".join("-"*12 for _ in epsilons) + "|"
    print(header)
    print(sep)
    for model_name in models:
        row_values = []
        for eps in epsilons:
            key = f"eps_{eps}"
            val = summary_results[model_name][key]["worst_case_P_forget"]
            row_values.append(f"{val*100:>9.2f}%")
        row = f"| {model_name:<20} | " + " | ".join(row_values) + " |"
        print(row)
    print(f"{'='*70}")

    print(f"\nAll images saved to: {output_dir}")
    print("Files per model per epsilon:")
    print("  - worst_case_eps_X.XXX.png  : Single worst-case reconstruction")
    print("  - worst_input_eps_X.XXX.png : The adversarial input that produced it")
    print("  - top16_worst_eps_X.XXX.png : Grid of 16 worst-case reconstructions")
    print("  - comparison_eps_X.XXX.png  : Seed -> Input -> Reconstruction (top 4)")


if __name__ == "__main__":
    main()
