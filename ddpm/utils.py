"""
Utility and plotting functions for diffusion models.
"""
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from torchvision.utils import save_image


def torch2hwcuint8(x, clip=False):
    """
    Convert tensor to HWC uint8 format for visualization.
    
    Args:
        x: input tensor
        clip: whether to clip values to [-1, 1] before conversion
    """
    if clip:
        x = torch.clamp(x, -1, 1)
    x = (x + 1.0) / 2.0
    return x


def get_beta_schedule(beta_schedule, *, beta_start, beta_end, num_diffusion_timesteps):
    """
    Get beta schedule for diffusion process.
    
    Args:
        beta_schedule: type of schedule ('quad', 'linear', 'const', 'jsd', 'sigmoid')
        beta_start: starting beta value
        beta_end: ending beta value
        num_diffusion_timesteps: number of timesteps
        
    Returns:
        numpy array of betas
    """
    def sigmoid(x):
        return 1 / (np.exp(-x) + 1)

    if beta_schedule == "quad":
        betas = (
            np.linspace(
                beta_start ** 0.5,
                beta_end ** 0.5,
                num_diffusion_timesteps,
                dtype=np.float64,
            )
            ** 2
        )
    elif beta_schedule == "linear":
        betas = np.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "const":
        betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "jsd":  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1.0 / np.linspace(
            num_diffusion_timesteps, 1, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "sigmoid":
        betas = np.linspace(-6, 6, num_diffusion_timesteps)
        betas = sigmoid(betas) * (beta_end - beta_start) + beta_start
    else:
        raise NotImplementedError(beta_schedule)
    assert betas.shape == (num_diffusion_timesteps,)
    return betas


def tensor_to_numpy_img(tensor, normalize=True):
    """
    Convert a single image tensor (C, H, W) to a numpy array (H, W, C)
    suitable for matplotlib, with optional normalization.
    
    Args:
        tensor: image tensor (C, H, W) or (H, W)
        normalize: whether to normalize to [0, 1] range
        
    Returns:
        numpy array (H, W, C) or (H, W)
    """
    # 1. Detach, move to CPU, and convert to numpy
    img_np = tensor.detach().cpu().numpy()
    
    # 2. Permute axes: (C, H, W) -> (H, W, C)
    if img_np.ndim == 3:
        # Handle grayscale images with single channel
        if img_np.shape[0] == 1:
            img_np = img_np.squeeze(0)
        else:
            # Color image: permute (C, H, W) -> (H, W, C)
            img_np = np.transpose(img_np, (1, 2, 0))
    
    # 3. Handle normalization (Matplotlib prefers [0, 1] for float images)
    if normalize:
        img_min = img_np.min()
        img_max = img_np.max()
        if img_max > img_min:
            # Scale to [0, 1] range
            img_np = (img_np - img_min) / (img_max - img_min)
    
    return img_np


@torch.no_grad()
def visualize_model_output(model, x0, t, c, e, b, cond_drop_prob, out_dir, prefix="step"):
    """
    Visualize model predictions and reconstructed image from given noise.
    
    Args:
        model: diffusion model (predicts noise ε̂)
        x0: clean image tensor (B, C, H, W)
        t: LongTensor of timesteps (B,)
        c: conditional labels (B,)
        e: noise tensor (B, C, H, W)
        b: beta schedule tensor (T,)
        cond_drop_prob: float, probability of dropping condition
        out_dir: directory to save outputs
        prefix: filename prefix for saved images
    """
    os.makedirs(out_dir, exist_ok=True)
    
    # Compute alpha_bar_t
    a = (1 - b).cumprod(dim=0).index_select(0, t).view(-1, 1, 1, 1)
    
    # Forward diffusion: generate x_t
    x_t = x0 * a.sqrt() + e * (1.0 - a).sqrt()
    
    # Predict noise
    eps_hat = model(x_t, t.float(), c, cond_drop_prob=cond_drop_prob, mode='test')
    
    # Reconstruct x0_hat from predicted noise
    x0_hat = (x_t - (1.0 - a).sqrt() * eps_hat) / a.sqrt()
    
    # Save visualizations
    save_image(x0, os.path.join(out_dir, f"{prefix}_clean.png"), normalize=True)
    save_image(x_t, os.path.join(out_dir, f"{prefix}_noisy.png"), normalize=True)
    save_image(eps_hat, os.path.join(out_dir, f"{prefix}_pred_noise.png"), normalize=True)
    save_image(x0_hat, os.path.join(out_dir, f"{prefix}_reconstructed.png"), normalize=True)
    
    # Compute and log basic stats
    mse_noise = torch.mean((eps_hat - e) ** 2).item()
    mse_x0 = torch.mean((x0_hat - x0) ** 2).item()
    print(f"[{prefix}] noise MSE={mse_noise:.6e}, recon MSE={mse_x0:.6e}")


def save_labeled_grid_matplotlib(
    x_t_adv,
    eps_pred,
    x0_hat,
    out_path,
    row_labels=None,
    col_labels=None,
    normalize=True,
):
    """
    Create a labeled grid using Matplotlib's subplots.
    
    Args:
        x_t_adv: adversarial latent tensor (B, C, H, W)
        eps_pred: predicted noise tensor (B, C, H, W)
        x0_hat: reconstructed image tensor (B, C, H, W)
        out_path: path to save the grid image
        row_labels: list of row labels (default: sample indices)
        col_labels: list of column labels (default: ["latent", "pred_noise", "reconstructed"])
        normalize: whether to normalize images
    """
    # Setup and Data Prep
    B, C, H, W = x_t_adv.shape
    n_rows = B
    n_cols = 3

    # Stack the tensors for easy iteration: (B, 3, C, H, W)
    images = torch.stack([x_t_adv, eps_pred, x0_hat], dim=1)

    if col_labels is None:
        col_labels = ["latent", "pred_noise", "reconstructed"]

    if row_labels is None:
        row_labels = [str(i) for i in range(n_rows)]

    # Matplotlib Setup
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(n_cols * 3.5 + 1.5, n_rows * 3.5)
    )

    # Handle the case of a single row/column output
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)

    # Populate Grid and Add Labels
    for i in range(n_rows):
        for j in range(n_cols):
            ax = axes[i, j]
            img_tensor = images[i, j]

            # Use the explicit conversion helper function
            img_np = tensor_to_numpy_img(img_tensor, normalize=normalize)
            
            # Matplotlib imshow
            ax.imshow(img_np)
            ax.axis('off')
            ax.set_aspect('equal')

            # Column Labels (only on the top row)
            if i == 0:
                ax.set_title(col_labels[j], fontsize=12)

        # Row Labels (using ax.set_ylabel on the first column's axis)
        axes[i, 0].set_ylabel(
            row_labels[i], 
            rotation=0, 
            labelpad=50, 
            fontsize=12, 
            weight='bold',
            ha='center'
        )

    # Adjust layout to prevent labels from overlapping
    plt.tight_layout()
    
    # Save the figure
    plt.savefig(out_path, bbox_inches='tight')
    plt.close(fig)  # Close the figure to free memory

