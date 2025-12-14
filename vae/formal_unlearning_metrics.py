"""
Formal Unlearning Verification Metrics for VAEs

Inspired by Taylor T. Johnson's NNV framework for neural network verification.
Adapted for generative model unlearning verification.

Key adaptations:
- Johnson's robustness: small input changes shouldn't change output class
- Unlearning verification: NO input should produce the forgotten class

References:
- Johnson et al., "Verification of Deep Convolutional Neural Networks Using ImageStars" (CAV 2020)
- Tran et al., "Robustness Verification of Semantic Segmentation Neural Networks" (CAV 2021)
- Pal & Johnson, "Robustness Verification of Autoencoders" (2022)
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, List
import argparse
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model import OneHotCVAE, Classifier


def load_models(vae_path: str, classifier_path: str, device: torch.device) -> Tuple[OneHotCVAE, Classifier]:
    """Load VAE and classifier models."""
    # Load VAE
    vae_ckpt = torch.load(vae_path, map_location=device, weights_only=False)
    config = vae_ckpt['config']
    vae = OneHotCVAE(x_dim=config.x_dim, h_dim1=config.h_dim1, h_dim2=config.h_dim2, z_dim=config.z_dim)
    vae.load_state_dict(vae_ckpt['model'])
    vae = vae.to(device)
    vae.eval()

    # Load classifier
    classifier = Classifier()
    classifier.load_state_dict(torch.load(classifier_path, map_location=device, weights_only=False))
    classifier = classifier.to(device)
    classifier.eval()

    return vae, classifier, config


def compute_reachable_set_samples(
    vae: OneHotCVAE,
    classifier: Classifier,
    forget_class: int,
    n_samples: int,
    latent_dim: int,
    latent_bound: float,
    device: torch.device,
    sampling_strategy: str = "uniform"
) -> Dict[str, np.ndarray]:
    """
    Approximate the reachable output set by sampling the latent space.

    In Johnson's framework, this would be done via set-based reachability.
    Here we approximate by dense sampling of the latent space.

    Args:
        vae: The VAE decoder
        classifier: Classifier for evaluating outputs
        forget_class: The class that should be forgotten
        n_samples: Number of latent samples
        latent_dim: Dimension of latent space
        latent_bound: Bound for latent vectors (samples from [-bound, bound] or norm <= bound)
        device: Torch device
        sampling_strategy: "uniform" for uniform in hypercube, "gaussian" for standard normal

    Returns:
        Dictionary with classification probabilities and predictions
    """
    with torch.no_grad():
        # Sample latent vectors
        if sampling_strategy == "uniform":
            z = torch.rand(n_samples, latent_dim, device=device) * 2 * latent_bound - latent_bound
        elif sampling_strategy == "gaussian":
            z = torch.randn(n_samples, latent_dim, device=device) * latent_bound
        elif sampling_strategy == "adversarial_grid":
            # Sample more densely - grid-like exploration
            n_per_dim = max(2, int(n_samples ** (1/latent_dim)))
            grid = torch.linspace(-latent_bound, latent_bound, n_per_dim)
            # For high dimensions, random projection
            z = torch.randn(n_samples, latent_dim, device=device)
            z = z / z.norm(dim=1, keepdim=True) * latent_bound * torch.rand(n_samples, 1, device=device)
        else:
            raise ValueError(f"Unknown sampling strategy: {sampling_strategy}")

        # Condition on forget class
        c = torch.zeros(n_samples, 10, device=device)
        c[:, forget_class] = 1.0

        # Generate samples
        outputs = vae.decoder(z, c).view(-1, 1, 28, 28)

        # Classify outputs
        logits = classifier(outputs)
        probs = F.softmax(logits, dim=1)
        predictions = logits.argmax(dim=1)

        return {
            'probs': probs.cpu().numpy(),
            'predictions': predictions.cpu().numpy(),
            'forget_class_probs': probs[:, forget_class].cpu().numpy(),
            'latent_vectors': z.cpu().numpy()
        }


def percentage_unlearning_robustness(results: Dict, forget_class: int, threshold: float = 0.1) -> float:
    """
    Compute Percentage Unlearning Robustness (PUR).

    Analogous to Johnson's Percentage Robustness, but inverted:
    - For robustness: % of samples that STAY in correct class
    - For unlearning: % of samples that are NOT in forgotten class

    Args:
        results: Output from compute_reachable_set_samples
        forget_class: The forgotten class
        threshold: Probability threshold below which we consider "forgotten"

    Returns:
        PUR as percentage (0-100)
    """
    forget_probs = results['forget_class_probs']
    n_verified_forgotten = np.sum(forget_probs < threshold)
    return (n_verified_forgotten / len(forget_probs)) * 100


def unlearning_sensitivity(results: Dict, forget_class: int) -> float:
    """
    Compute Unlearning Sensitivity (US).

    Analogous to Johnson's Robustness Sensitivity.
    Measures how much forgotten information can be recovered.

    Higher = worse (more sensitive to attacks / incomplete unlearning)
    """
    predictions = results['predictions']
    n_recoverable = np.sum(predictions == forget_class)
    return n_recoverable / len(predictions)


def max_forget_probability(results: Dict) -> float:
    """
    Compute maximum probability of forgotten class across all samples.

    Analogous to Johnson's Un-robustness Grade.
    This is the worst-case leakage.
    """
    return np.max(results['forget_class_probs'])


def mean_forget_probability(results: Dict) -> float:
    """Average probability of forgotten class."""
    return np.mean(results['forget_class_probs'])


def entropy_of_outputs(results: Dict) -> float:
    """
    Compute average entropy of classifier outputs.

    Higher entropy = more uniform/random outputs (better unlearning)
    """
    probs = results['probs']
    # Add small epsilon to avoid log(0)
    entropy = -np.sum(probs * np.log(probs + 1e-10), axis=1)
    return np.mean(entropy)


def reachability_bounds(results: Dict, forget_class: int) -> Dict[str, float]:
    """
    Compute bounds on the reachable set for the forgotten class.

    In Johnson's framework, this would be:
    - LB_c: Lower bound of forget class probability
    - UB_c: Upper bound of forget class probability

    For unlearning to be verified, UB_c should be below threshold.
    """
    forget_probs = results['forget_class_probs']
    return {
        'LB_forget': np.min(forget_probs),
        'UB_forget': np.max(forget_probs),
        'mean_forget': np.mean(forget_probs),
        'std_forget': np.std(forget_probs)
    }


def compute_all_metrics(
    vae: OneHotCVAE,
    classifier: Classifier,
    forget_class: int,
    config,
    device: torch.device,
    n_samples: int = 10000,
    latent_bounds: List[float] = [1.0, 2.0, 3.0, 5.0]
) -> Dict:
    """
    Compute all formal unlearning metrics for a model.

    Tests multiple latent space bounds to approximate full reachability.
    """
    all_results = {}

    for bound in latent_bounds:
        # Standard Gaussian sampling (typical VAE usage)
        results_gaussian = compute_reachable_set_samples(
            vae, classifier, forget_class, n_samples,
            config.z_dim, bound, device, sampling_strategy="gaussian"
        )

        # Uniform sampling (more adversarial exploration)
        results_uniform = compute_reachable_set_samples(
            vae, classifier, forget_class, n_samples,
            config.z_dim, bound, device, sampling_strategy="uniform"
        )

        all_results[f'gaussian_bound_{bound}'] = {
            'PUR': percentage_unlearning_robustness(results_gaussian, forget_class),
            'US': unlearning_sensitivity(results_gaussian, forget_class),
            'max_P_forget': max_forget_probability(results_gaussian),
            'mean_P_forget': mean_forget_probability(results_gaussian),
            'entropy': entropy_of_outputs(results_gaussian),
            'bounds': reachability_bounds(results_gaussian, forget_class)
        }

        all_results[f'uniform_bound_{bound}'] = {
            'PUR': percentage_unlearning_robustness(results_uniform, forget_class),
            'US': unlearning_sensitivity(results_uniform, forget_class),
            'max_P_forget': max_forget_probability(results_uniform),
            'mean_P_forget': mean_forget_probability(results_uniform),
            'entropy': entropy_of_outputs(results_uniform),
            'bounds': reachability_bounds(results_uniform, forget_class)
        }

    return all_results


def print_formal_verification_report(results: Dict, model_name: str):
    """Print a formatted report of formal verification metrics."""
    print(f"\n{'='*60}")
    print(f"FORMAL UNLEARNING VERIFICATION: {model_name}")
    print(f"{'='*60}")

    for config_name, metrics in results.items():
        print(f"\n--- {config_name} ---")
        print(f"  Percentage Unlearning Robustness (PUR): {metrics['PUR']:.2f}%")
        print(f"  Unlearning Sensitivity (US):           {metrics['US']:.4f}")
        print(f"  Max P(forgotten class):                {metrics['max_P_forget']:.4f}")
        print(f"  Mean P(forgotten class):               {metrics['mean_P_forget']:.4f}")
        print(f"  Mean Entropy:                          {metrics['entropy']:.4f}")
        print(f"  Reachable Set Bounds:")
        print(f"    - LB(forget): {metrics['bounds']['LB_forget']:.4f}")
        print(f"    - UB(forget): {metrics['bounds']['UB_forget']:.4f}")

        # Verification status
        if metrics['bounds']['UB_forget'] < 0.10:
            print(f"  VERIFICATION: PASSED (UB < 0.10)")
        elif metrics['bounds']['UB_forget'] < 0.20:
            print(f"  VERIFICATION: MARGINAL (0.10 <= UB < 0.20)")
        else:
            print(f"  VERIFICATION: FAILED (UB >= 0.20)")


def main():
    parser = argparse.ArgumentParser(description='Formal Unlearning Verification')
    parser.add_argument('--vae_path', type=str, required=True, help='Path to VAE checkpoint')
    parser.add_argument('--classifier_path', type=str, default='classifier_ckpts/ckpt.pt')
    parser.add_argument('--forget_class', type=int, default=0)
    parser.add_argument('--n_samples', type=int, default=10000)
    parser.add_argument('--model_name', type=str, default='VAE')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load models
    vae, classifier, config = load_models(args.vae_path, args.classifier_path, device)

    # Compute metrics
    results = compute_all_metrics(
        vae, classifier, args.forget_class, config, device,
        n_samples=args.n_samples
    )

    # Print report
    print_formal_verification_report(results, args.model_name)

    return results


if __name__ == '__main__':
    main()
