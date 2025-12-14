# prerequisites
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
import pickle
import tqdm
import argparse
import logging
import os

from torchvision.models import vgg16
from train_cvae_cifar10 import OneHotCVAE, loss_function


def parse_args_and_ckpt(device):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt_folder", type=str, required=True, help="Path to folder of original VAE"
    )
    parser.add_argument(
        "--n_fim_samples", type=int, default=50000, help="Number of samples to calculate FIM with. Only applicable for true FIM."
    )

    args = parser.parse_args()
    ckpt_path = os.path.join(args.ckpt_folder, "ckpts/ckpt.pt")
    ckpt = torch.load(ckpt_path, map_location=device)

    return args, ckpt


def save_fim(vae, config, args, device):
    fisher_dict = {}
    params_mle_dict = {}

    # initialize Fisher and MLE parameter storage
    for name, param in vae.named_parameters():
        params_mle_dict[name] = param.data.clone()
        fisher_dict[name] = torch.zeros_like(param.data)

    for _ in tqdm.tqdm(range(args.n_fim_samples)):
        with torch.no_grad():
            z = torch.randn(1, args.z_dim, device=device)
            c = torch.randint(0, 10, (1,), device=device)
            c_onehot = F.one_hot(c, 10).float()
            vae.eval()
            sample = vae.decode(z, c_onehot)

        vae.train()
        vae.zero_grad()

        # forward pass: CIFAR-10 samples have shape [B, 3, 32, 32]
        recon_batch, mu, log_var = vae(sample, c_onehot)
        loss = loss_function(recon_batch, sample, mu, log_var, vgg)
        loss.backward()

        for name, param in vae.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any():
                    print(f"NAN detected in {name}")
                fisher_dict[name] += (param.grad.data ** 2) / args.n_fim_samples

    os.makedirs(config.exp_root_dir, exist_ok=True)
    with open(os.path.join(config.exp_root_dir, "fisher_dict.pkl"), "wb") as f:
        pickle.dump(fisher_dict, f)
    with open(os.path.join(config.exp_root_dir, "params_mle_dict.pkl"), "wb") as f:
        pickle.dump(params_mle_dict, f)


def one_class_cifar10_dataset(class_label):
    """Return train/test loaders containing only one CIFAR-10 class."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # normalize RGB channels
    ])

    train_dataset = datasets.CIFAR10(
        './dataset', train=True, download=True, transform=transform
    )
    test_dataset = datasets.CIFAR10(
        './dataset', train=False, download=True, transform=transform
    )

    def find_indices(targets, condition):
        return [i for i, t in enumerate(targets) if t == condition]

    train_idx = find_indices(train_dataset.targets, class_label)
    test_idx = find_indices(test_dataset.targets, class_label)

    train_subset = torch.utils.data.Subset(train_dataset, train_idx)
    test_subset = torch.utils.data.Subset(test_dataset, test_idx)

    train_loader = torch.utils.data.DataLoader(train_subset, batch_size=1, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_subset, batch_size=1, shuffle=True)

    return train_loader, test_loader


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    global vgg

    # Parse args + load checkpoint
    args, ckpt = parse_args_and_ckpt(device)
    config = ckpt["config"]

    vgg = vgg16(weights="IMAGENET1K_V1").features[:9].to(device).eval()
    for p in vgg.parameters():
        p.requires_grad_(False)   # freeze weights
    args.z_dim = 256 # TODO: remove this later
    
    # Build model (CIFAR-10 version)
    vae = OneHotCVAE(z_dim=args.z_dim, num_classes=10).to(device)
    vae.load_state_dict(ckpt["model"])
    vae.train()

    save_fim(vae, config, args, device)