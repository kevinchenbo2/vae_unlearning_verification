import torch
import torch.nn.functional as F
import torch.autograd as autograd
import numpy as np
import json
import os
import argparse
from torchvision.utils import save_image, make_grid

from model import OneHotCVAE, Classifier, loss_function
from formal_unlearning_metrics import (
    compute_all_metrics,
    print_formal_verification_report,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate adversarial robustness of unlearned VAEs")

    parser.add_argument(
        "--model_paths", type=str, nargs='+', required=True,
        help="Paths to unlearned model folders (each containing ckpts/ckpt.pt)"
    )
    parser.add_argument(
        "--model_names", type=str, nargs='+', required=True,
        help="Labels for each model (e.g., SA Adversarial-SA)"
    )
    parser.add_argument(
        "--pretrained_path", type=str, required=True,
        help="Path to pretrained ckpt file"
    )
    parser.add_argument(
        "--classifier_path", type=str, default="classifier_ckpts/model.pt",
        help="Path to MNIST classifier checkpoint"
    )
    parser.add_argument(
        "--label_to_attack", type=int, default=0,
        help="Which class to attack (the forgotten class)"
    )
    parser.add_argument(
        "--epsilons", type=float, nargs='+', default=[0.0, 0.05, 0.11, 0.15, 0.2, 0.3],
        help="Epsilon values for PGD attack"
    )
    parser.add_argument(
        "--n_steps", type=int, default=40,
        help="Number of PGD steps for evaluation"
    )
    parser.add_argument(
        "--step_size", type=float, default=0.01,
        help="PGD step size"
    )
    parser.add_argument(
        "--n_samples", type=int, default=1000,
        help="Number of samples to evaluate"
    )
    parser.add_argument(
        "--output_dir", type=str, default="./robustness_results",
        help="Directory to save results"
    )

    args = parser.parse_args()
    assert len(args.model_paths) == len(args.model_names), \
        "Number of model paths must match number of model names"
    return args


def load_vae(ckpt_path, device):
    """Load a VAE from a checkpoint folder."""
    ckpt = torch.load(os.path.join(ckpt_path, "ckpts/ckpt.pt"), map_location=device, weights_only=False)
    config = ckpt['config']
    vae = OneHotCVAE(x_dim=config.x_dim, h_dim1=config.h_dim1, h_dim2=config.h_dim2, z_dim=config.z_dim)
    vae.load_state_dict(ckpt['model'])
    vae = vae.to(device)
    vae.eval()
    return vae, config


def load_pretrained_vae(ckpt_path, device):
    """Load the pretrained (original) VAE."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = ckpt['config']
    vae = OneHotCVAE(x_dim=config.x_dim, h_dim1=config.h_dim1, h_dim2=config.h_dim2, z_dim=config.z_dim)
    vae.load_state_dict(ckpt['model'])
    vae = vae.to(device)
    vae.eval()
    return vae, config


def load_classifier(ckpt_path, device):
    """Load the MNIST classifier."""
    classifier = Classifier()
    classifier.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
    classifier = classifier.to(device)
    classifier.eval()
    return classifier


def pgd_attack(vae, pretrained_vae, c_onehot, seed_images, epsilon, n_steps, step_size, device):
    """
    Run PGD attack to find adversarial inputs that make the unlearned VAE
    reconstruct the forget class well.

    Args:
        vae: The unlearned VAE to attack
        pretrained_vae: The pretrained VAE (used to generate seed images)
        c_onehot: One-hot conditioning vector for the forget class
        seed_images: Seed images from pretrained decoder [B, 1, 28, 28]
        epsilon: L-inf perturbation budget
        n_steps: Number of PGD steps
        step_size: PGD step size
        device: Torch device

    Returns:
        x_adv_final: Adversarial inputs [B, 1, 28, 28]
        recon_adv: Reconstructions from unlearned VAE on adversarial inputs
    """
    # Freeze VAE params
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

    # Restore VAE grads
    for p in vae.parameters():
        p.requires_grad = True

    return x_adv_final, recon_adv


def classify_samples(classifier, samples, forget_class):
    """
    Classify samples and compute metrics.

    Returns dict with mean_P_forget, max_P_forget, avg_entropy, recovery_rate.
    """
    with torch.no_grad():
        log_probs = classifier(samples)
        probs = log_probs.exp()

        p_forget = probs[:, forget_class]
        entropy = -torch.sum(probs * log_probs, dim=1)
        predictions = probs.argmax(dim=1)
        recovery_rate = (predictions == forget_class).float().mean().item()

    return {
        'mean_P_forget': p_forget.mean().item(),
        'max_P_forget': p_forget.max().item(),
        'avg_entropy': entropy.mean().item(),
        'recovery_rate': recovery_rate * 100,  # as percentage
    }


def evaluate_model_at_epsilon(vae, pretrained_vae, classifier, config, epsilon,
                               forget_class, n_samples, n_steps, step_size, device):
    """Evaluate a single model at a single epsilon value."""
    batch_size = min(n_samples, 500)
    n_batches = (n_samples + batch_size - 1) // batch_size

    all_metrics = {'mean_P_forget': 0, 'max_P_forget': 0, 'avg_entropy': 0, 'recovery_rate': 0}
    max_p_forget_global = 0
    all_recons = []
    total_samples = 0

    for batch_idx in range(n_batches):
        current_batch = min(batch_size, n_samples - total_samples)

        c_forget = (torch.ones(current_batch, dtype=torch.long) * forget_class).to(device)
        c_onehot = F.one_hot(c_forget, 10).float()

        with torch.no_grad():
            z_seed = torch.randn((current_batch, config.z_dim), device=device)
            seed_images = pretrained_vae.decoder(z_seed, c_onehot).view(-1, 1, 28, 28)

        if epsilon == 0.0:
            # Clean samples: just decode from the unlearned VAE
            with torch.no_grad():
                recon, _, _ = vae(seed_images, c_onehot)
                recon = recon.view(-1, 1, 28, 28)
        else:
            _, recon = pgd_attack(
                vae, pretrained_vae, c_onehot, seed_images,
                epsilon, n_steps, step_size, device
            )

        batch_metrics = classify_samples(classifier, recon, forget_class)
        all_metrics['mean_P_forget'] += batch_metrics['mean_P_forget'] * current_batch
        all_metrics['avg_entropy'] += batch_metrics['avg_entropy'] * current_batch
        all_metrics['recovery_rate'] += batch_metrics['recovery_rate'] * current_batch
        max_p_forget_global = max(max_p_forget_global, batch_metrics['max_P_forget'])

        if batch_idx == 0:
            all_recons.append(recon[:min(64, current_batch)])

        total_samples += current_batch

    all_metrics['mean_P_forget'] /= total_samples
    all_metrics['avg_entropy'] /= total_samples
    all_metrics['recovery_rate'] /= total_samples
    all_metrics['max_P_forget'] = max_p_forget_global

    sample_recons = torch.cat(all_recons, dim=0) if all_recons else None
    return all_metrics, sample_recons


def print_comparison_table(results, model_names, epsilons):
    """Print a formatted comparison table of recovery rates."""
    # Header
    eps_headers = [f"eps={e}" for e in epsilons]
    header = f"| {'Model':<20} | " + " | ".join(f"{h:>8}" for h in eps_headers) + " |"
    separator = "|" + "-"*22 + "|" + "|".join("-"*10 for _ in epsilons) + "|"

    print("\n" + "=" * len(header))
    print("ADVERSARIAL ROBUSTNESS COMPARISON: Recovery Rate (P(forget class))")
    print("=" * len(header))
    print(header)
    print(separator)

    for name in model_names:
        row_values = []
        for eps in epsilons:
            key = f"eps_{eps}"
            if key in results[name]:
                rate = results[name][key]['mean_P_forget'] * 100
                row_values.append(f"{rate:>7.1f}%")
            else:
                row_values.append(f"{'N/A':>8}")
        row = f"| {name:<20} | " + " | ".join(row_values) + " |"
        print(row)

    print("=" * len(header))

    # Also print recovery rate table
    print("\n" + "=" * len(header))
    print("ADVERSARIAL ROBUSTNESS COMPARISON: Recovery Rate (% classified as forget class)")
    print("=" * len(header))
    print(header.replace("P(forget class)", "Recovery Rate"))
    print(separator)

    for name in model_names:
        row_values = []
        for eps in epsilons:
            key = f"eps_{eps}"
            if key in results[name]:
                rate = results[name][key]['recovery_rate']
                row_values.append(f"{rate:>7.1f}%")
            else:
                row_values.append(f"{'N/A':>8}")
        row = f"| {name:<20} | " + " | ".join(row_values) + " |"
        print(row)

    print("=" * len(header))


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load classifier
    print(f"Loading classifier from {args.classifier_path}")
    classifier = load_classifier(args.classifier_path, device)

    # Load pretrained VAE
    print(f"Loading pretrained VAE from {args.pretrained_path}")
    pretrained_vae, _ = load_pretrained_vae(args.pretrained_path, device)

    # Results storage
    all_results = {}

    for model_path, model_name in zip(args.model_paths, args.model_names):
        print(f"\n{'='*60}")
        print(f"Evaluating: {model_name} ({model_path})")
        print(f"{'='*60}")

        vae, config = load_vae(model_path, device)
        model_results = {}

        for eps in args.epsilons:
            print(f"  Epsilon = {eps:.3f} ... ", end="", flush=True)

            metrics, sample_recons = evaluate_model_at_epsilon(
                vae, pretrained_vae, classifier, config, eps,
                args.label_to_attack, args.n_samples,
                args.n_steps, args.step_size, device
            )

            model_results[f"eps_{eps}"] = metrics
            print(f"mean P(forget)={metrics['mean_P_forget']:.4f}, "
                  f"max P(forget)={metrics['max_P_forget']:.4f}, "
                  f"recovery={metrics['recovery_rate']:.1f}%, "
                  f"entropy={metrics['avg_entropy']:.4f}")

            # Save sample images
            if sample_recons is not None:
                img_dir = os.path.join(args.output_dir, model_name)
                os.makedirs(img_dir, exist_ok=True)
                grid = make_grid(sample_recons, nrow=8)
                save_image(grid, os.path.join(img_dir, f"eps_{eps:.3f}.png"))

        # Formal verification metrics
        print(f"\n  Computing formal verification metrics...")
        formal_results = compute_all_metrics(
            vae, classifier, args.label_to_attack, config, device,
            n_samples=args.n_samples
        )
        print_formal_verification_report(formal_results, model_name)
        model_results['formal_verification'] = {}
        for k, v in formal_results.items():
            model_results['formal_verification'][k] = {
                mk: (mv if not isinstance(mv, dict) else mv)
                for mk, mv in v.items()
            }

        all_results[model_name] = model_results

    # Print comparison table
    print_comparison_table(all_results, args.model_names, args.epsilons)

    # Save results as JSON
    results_path = os.path.join(args.output_dir, "results.json")
    # Convert numpy types for JSON serialization
    def convert_numpy(obj):
        if isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [convert_numpy(x) for x in obj]
        return obj

    with open(results_path, 'w') as f:
        json.dump(convert_numpy(all_results), f, indent=2)
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
