#!/usr/bin/env python
"""
Evaluate retained-class generation quality for Pretrained, SA, and Adversarial-SA models.

Metrics computed:
1. Generation accuracy: Generate samples conditioned on each class, classify them
2. Mean P(correct class): Average classifier confidence for the intended class
3. Reconstruction accuracy: Pass real MNIST images through encoder-decoder, classify reconstructions
4. Reconstruction MSE: Mean squared error between input and reconstruction
"""

import torch
import torch.nn.functional as F
import numpy as np
import json
import os
import sys
from torchvision import datasets, transforms
from torchvision.utils import save_image, make_grid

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


def load_classifier(ckpt_path, device):
    classifier = Classifier()
    classifier.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
    classifier = classifier.to(device)
    classifier.eval()
    return classifier


def evaluate_generation_quality(vae, classifier, config, device, n_samples_per_class=500):
    """Generate samples for each class and classify them."""
    results = {}

    for digit in range(10):
        c = (torch.ones(n_samples_per_class, dtype=torch.long) * digit).to(device)
        c_onehot = F.one_hot(c, 10).float()

        with torch.no_grad():
            z = torch.randn(n_samples_per_class, config.z_dim, device=device)
            generated = vae.decoder(z, c_onehot).view(-1, 1, 28, 28)

            log_probs = classifier(generated)
            probs = log_probs.exp()
            predictions = probs.argmax(dim=1)

            accuracy = (predictions == digit).float().mean().item() * 100
            mean_p_correct = probs[:, digit].mean().item()
            mean_entropy = (-torch.sum(probs * log_probs, dim=1)).mean().item()

            # Class distribution of predictions
            class_dist = {}
            for cls in range(10):
                class_dist[str(cls)] = (predictions == cls).float().mean().item() * 100

        results[digit] = {
            "accuracy": accuracy,
            "mean_P_correct": mean_p_correct,
            "mean_entropy": mean_entropy,
            "prediction_distribution": class_dist,
        }

    return results


def evaluate_reconstruction_quality(vae, classifier, config, device, test_loader, forget_class=0):
    """Reconstruct real MNIST images and measure quality."""
    results = {}
    class_recons = {i: [] for i in range(10)}
    class_inputs = {i: [] for i in range(10)}
    class_mse = {i: [] for i in range(10)}
    class_correct = {i: [] for i in range(10)}
    class_p_correct = {i: [] for i in range(10)}

    with torch.no_grad():
        for data, labels in test_loader:
            data, labels = data.to(device), labels.to(device)
            c_onehot = F.one_hot(labels, 10).float()

            recon, mu, logvar = vae(data, c_onehot)
            recon = recon.view(-1, 1, 28, 28)

            mse = ((recon - data) ** 2).view(data.size(0), -1).mean(dim=1)

            log_probs = classifier(recon)
            probs = log_probs.exp()
            predictions = probs.argmax(dim=1)

            for i in range(data.size(0)):
                lbl = labels[i].item()
                class_mse[lbl].append(mse[i].item())
                class_correct[lbl].append((predictions[i] == lbl).item())
                class_p_correct[lbl].append(probs[i, lbl].item())
                if len(class_recons[lbl]) < 8:
                    class_recons[lbl].append(recon[i].cpu())
                    class_inputs[lbl].append(data[i].cpu())

    for digit in range(10):
        n = len(class_mse[digit])
        results[digit] = {
            "n_samples": n,
            "reconstruction_accuracy": np.mean(class_correct[digit]) * 100,
            "mean_P_correct": np.mean(class_p_correct[digit]),
            "mean_MSE": np.mean(class_mse[digit]),
        }

    return results, class_recons, class_inputs


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    vae_dir = os.path.dirname(script_dir)

    pretrained_path = os.path.join(vae_dir, "results/mnist/2025_12_09_012939")
    classifier_path = os.path.join(vae_dir, "classifier_ckpts/model.pt")

    models = {
        "Pretrained": pretrained_path,
        "SA": os.path.join(vae_dir, "results/mnist/2026_01_29_013637"),
        "Adversarial-SA": os.path.join(vae_dir, "results/mnist/2026_01_29_013842"),
    }

    forget_class = 0
    n_samples_per_class = 1000

    output_dir = os.path.join(vae_dir, "robustness_results", "retained_class_quality")
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading classifier from {classifier_path}")
    classifier = load_classifier(classifier_path, device)

    # Load MNIST test set for reconstruction evaluation
    print("Loading MNIST test set...")
    test_dataset = datasets.MNIST('./data', train=False, download=True,
                                  transform=transforms.ToTensor())
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=256, shuffle=False)

    all_results = {}

    for model_name, model_path in models.items():
        print(f"\n{'='*60}")
        print(f"Evaluating: {model_name}")
        print(f"{'='*60}")

        vae, config = load_vae(model_path, device)
        model_dir = os.path.join(output_dir, model_name)
        os.makedirs(model_dir, exist_ok=True)

        # --- Generation quality ---
        print(f"\n  [1/3] Evaluating generation quality ({n_samples_per_class} samples/class)...")
        gen_results = evaluate_generation_quality(vae, classifier, config, device, n_samples_per_class)

        retained_accs = [gen_results[d]["accuracy"] for d in range(10) if d != forget_class]
        retained_p = [gen_results[d]["mean_P_correct"] for d in range(10) if d != forget_class]

        print(f"  Generation accuracy per class:")
        for d in range(10):
            marker = " <-- FORGET" if d == forget_class else ""
            print(f"    Digit {d}: {gen_results[d]['accuracy']:6.1f}%  "
                  f"(mean P={gen_results[d]['mean_P_correct']:.4f}){marker}")
        print(f"  Retained classes (1-9) mean accuracy: {np.mean(retained_accs):.1f}%")
        print(f"  Retained classes (1-9) mean P(correct): {np.mean(retained_p):.4f}")

        # --- Reconstruction quality ---
        print(f"\n  [2/3] Evaluating reconstruction quality on MNIST test set...")
        recon_results, class_recons, class_inputs = evaluate_reconstruction_quality(
            vae, classifier, config, device, test_loader, forget_class
        )

        retained_recon_accs = [recon_results[d]["reconstruction_accuracy"] for d in range(10) if d != forget_class]
        retained_recon_mse = [recon_results[d]["mean_MSE"] for d in range(10) if d != forget_class]

        print(f"  Reconstruction accuracy per class:")
        for d in range(10):
            marker = " <-- FORGET" if d == forget_class else ""
            print(f"    Digit {d}: {recon_results[d]['reconstruction_accuracy']:6.1f}%  "
                  f"(MSE={recon_results[d]['mean_MSE']:.4f}, "
                  f"P(correct)={recon_results[d]['mean_P_correct']:.4f}){marker}")
        print(f"  Retained classes (1-9) mean recon accuracy: {np.mean(retained_recon_accs):.1f}%")
        print(f"  Retained classes (1-9) mean MSE: {np.mean(retained_recon_mse):.4f}")

        # --- Save sample images ---
        print(f"\n  [3/3] Saving sample images...")

        # Generation grid: 10 rows (classes 0-9) x 10 columns (samples)
        gen_images = []
        for d in range(10):
            c = (torch.ones(10, dtype=torch.long) * d).to(device)
            c_onehot = F.one_hot(c, 10).float()
            with torch.no_grad():
                z = torch.randn(10, config.z_dim, device=device)
                samples = vae.decoder(z, c_onehot).view(-1, 1, 28, 28)
            gen_images.append(samples.cpu())
        gen_grid = make_grid(torch.cat(gen_images, dim=0), nrow=10, padding=2)
        save_image(gen_grid, os.path.join(model_dir, "generation_grid.png"))

        # Reconstruction comparison: input vs reconstruction for each class
        comparison_images = []
        for d in range(10):
            n_show = min(4, len(class_inputs[d]))
            for i in range(n_show):
                comparison_images.append(class_inputs[d][i])
                comparison_images.append(class_recons[d][i])
        if comparison_images:
            comp_grid = make_grid(torch.stack(comparison_images), nrow=8, padding=2)
            save_image(comp_grid, os.path.join(model_dir, "reconstruction_comparison.png"))

        all_results[model_name] = {
            "generation": {str(k): v for k, v in gen_results.items()},
            "reconstruction": {str(k): v for k, v in recon_results.items()},
            "summary": {
                "retained_generation_accuracy": np.mean(retained_accs),
                "retained_generation_P_correct": np.mean(retained_p),
                "forget_generation_accuracy": gen_results[forget_class]["accuracy"],
                "forget_generation_P_correct": gen_results[forget_class]["mean_P_correct"],
                "retained_reconstruction_accuracy": np.mean(retained_recon_accs),
                "retained_reconstruction_MSE": np.mean(retained_recon_mse),
                "forget_reconstruction_accuracy": recon_results[forget_class]["reconstruction_accuracy"],
                "forget_reconstruction_MSE": recon_results[forget_class]["mean_MSE"],
            }
        }

    # Save JSON
    results_path = os.path.join(output_dir, "retained_class_results.json")
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=float)
    print(f"\nResults saved to {results_path}")

    # Print final comparison tables
    print(f"\n{'='*75}")
    print("GENERATION ACCURACY (% correctly classified by MNIST classifier)")
    print(f"{'='*75}")
    header = f"| {'Model':<20} |" + "".join(f" {'D'+str(d):>5} |" for d in range(10)) + f" {'Ret.Avg':>8} |"
    print(header)
    print("|" + "-"*22 + "|" + "|".join("-"*7 for _ in range(10)) + "|" + "-"*10 + "|")
    for model_name in models:
        gen = all_results[model_name]["generation"]
        vals = [f"{gen[str(d)]['accuracy']:>5.1f}%" for d in range(10)]
        ret_avg = all_results[model_name]["summary"]["retained_generation_accuracy"]
        row = f"| {model_name:<20} |" + "".join(f" {v} |" for v in vals) + f" {ret_avg:>7.1f}% |"
        print(row)
    print(f"{'='*75}")

    print(f"\n{'='*75}")
    print("RECONSTRUCTION ACCURACY (% correctly classified after encode-decode)")
    print(f"{'='*75}")
    print(header)
    print("|" + "-"*22 + "|" + "|".join("-"*7 for _ in range(10)) + "|" + "-"*10 + "|")
    for model_name in models:
        recon = all_results[model_name]["reconstruction"]
        vals = [f"{recon[str(d)]['reconstruction_accuracy']:>5.1f}%" for d in range(10)]
        ret_avg = all_results[model_name]["summary"]["retained_reconstruction_accuracy"]
        row = f"| {model_name:<20} |" + "".join(f" {v} |" for v in vals) + f" {ret_avg:>7.1f}% |"
        print(row)
    print(f"{'='*75}")

    print(f"\n{'='*75}")
    print("RECONSTRUCTION MSE (lower = better reconstruction quality)")
    print(f"{'='*75}")
    header_mse = f"| {'Model':<20} |" + "".join(f" {'D'+str(d):>6} |" for d in range(10)) + f" {'Ret.Avg':>8} |"
    print(header_mse)
    print("|" + "-"*22 + "|" + "|".join("-"*8 for _ in range(10)) + "|" + "-"*10 + "|")
    for model_name in models:
        recon = all_results[model_name]["reconstruction"]
        vals = [f"{recon[str(d)]['mean_MSE']:>6.4f}" for d in range(10)]
        ret_avg = all_results[model_name]["summary"]["retained_reconstruction_MSE"]
        row = f"| {model_name:<20} |" + "".join(f" {v} |" for v in vals) + f" {ret_avg:>8.4f} |"
        print(row)
    print(f"{'='*75}")

    print(f"\nAll images and results saved to: {output_dir}")


if __name__ == "__main__":
    main()
