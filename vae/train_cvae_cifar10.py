# ===========================
# File: train_cvae_cifar10.py
# ===========================

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.utils import save_image, make_grid
import argparse
import os
import logging
from itertools import cycle

# ---------------------------
# Model: Convolutional OneHotCVAE
# ---------------------------

from torchvision.models import vgg16
from utils import get_config_and_setup_dirs
# vgg = vgg16(weights="IMAGENET1K_V1").features[:9].eval()

class OneHotCVAE(nn.Module):
    def __init__(self, z_dim=128, num_classes=10):
        super().__init__()
        self.z_dim = z_dim
        self.num_classes = num_classes
        self.enc = nn.Sequential(
            nn.Conv2d(3 + num_classes, 64, 4, 2, 1),   # 32x32 -> 16x16
            nn.ReLU(True),
            nn.Conv2d(64, 128, 4, 2, 1),               # 16x16 -> 8x8
            nn.ReLU(True),
            nn.Conv2d(128, 256, 4, 2, 1),              # 8x8 -> 4x4
            nn.ReLU(True),
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(256 * 4 * 4, z_dim)
        self.fc_logvar = nn.Linear(256 * 4 * 4, z_dim)
        self.fc_dec = nn.Linear(z_dim + num_classes, 256 * 4 * 4)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),     # 4x4 -> 8x8
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),      # 8x8 -> 16x16
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 3, 4, 2, 1),        # 16x16 -> 32x32
            nn.Tanh(),                                 # output in [-1,1]
        )

    def encode(self, x, c):
        # concatenate one-hot conditioning as extra channels
        c_img = c[:, :, None, None].expand(-1, self.num_classes, x.size(2), x.size(3))
        x_in = torch.cat([x, c_img], dim=1)
        h = self.enc(x_in)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, c):
        zc = torch.cat([z, c], dim=1)
        h = self.fc_dec(zc).view(-1, 256, 4, 4)
        return self.dec(h)

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, c)
        return recon, mu, logvar


# ---------------------------
# Loss Function
# ---------------------------
def loss_function(recon_x, x, mu, logvar, vgg):
    # MSE reconstruction + KL divergence
    mse = F.mse_loss(recon_x, x, reduction='mean')
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    with torch.no_grad():
        feat_x = vgg(x)
        feat_recon = vgg(recon_x)
    perceptual = F.mse_loss(feat_recon, feat_x)
    loss = mse + 0.1 * perceptual + 0.01 * kld
    return loss
    # return mse + 0.01 * kld


# ---------------------------
# Training / Testing / Sampling
# ---------------------------
def train():
    vae.train()
    train_loss = 0
    for step in range(1, args.n_iters + 1):
        data, label = next(train_iter)
        data = data.to(device)
        label = F.one_hot(label, 10).float().to(device)
        optimizer.zero_grad()
        recon, mu, logvar = vae(data, label)
        loss = loss_function(recon, data, mu, logvar, vgg)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

        if step % args.log_freq == 0:
            avg_train_loss = train_loss / args.log_freq
            avg_test_loss = test()
            logging.info(f"Step [{step}/{args.n_iters}] "
                         f"Train Loss: {avg_train_loss:.6f}  "
                         f"Test Loss: {avg_test_loss:.6f}")
            sample(step)
            train_loss = 0


def test():
    vae.eval()
    test_loss = 0
    with torch.no_grad():
        for data, label in test_loader:
            data = data.to(device)
            label = F.one_hot(label, 10).float().to(device)
            recon, mu, logvar = vae(data, label)
            test_loss += loss_function(recon, data, mu, logvar, vgg).item()
    return test_loss / len(test_loader)


def sample(step):
    vae.eval()
    with torch.no_grad():
        z = torch.randn((args.n_vis_samples, args.z_dim)).to(device)
        c = torch.repeat_interleave(torch.arange(10), args.n_vis_samples // 10).to(device)
        c = F.one_hot(c, 10).float()
        out = vae.decode(z, c).view(-1, 3, 32, 32)
        grid = make_grid(out, nrow=args.n_vis_samples // 10, normalize=True, value_range=(-1, 1))
        save_path = os.path.join(config.log_dir, f"step_{step}.png")
        save_image(grid, save_path)
        logging.info(f"Saved samples to {save_path}")


# ---------------------------
# Main
# ---------------------------

def parse_args_and_config():
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--config", type=str, default="mnist.yaml", help="Path to config file"
    )


    
    parser.add_argument(
        "--data_path", type=str, default="./dataset", help="Path to   dataset"
    )
    
    parser.add_argument(
        "--batch_size", type=int, default=256, help='Batch size for training'
    )
    
    parser.add_argument(
        "--n_iters", type=int, default=100000, help='Number of training iterations'
    )
    
    parser.add_argument(
        "--log_freq", type=int, default = 5000, help='Logging frequency while training'
    )
    
    parser.add_argument(
        "--n_vis_samples", type=int, default=100, help='Number of samples to visualize while logging'
    )
    
    parser.add_argument(
        "--lr", type=float, default=0.0001, help='Learning rate'
    )
    parser.add_argument("--ckpt_dir", type=str, default="./checkpoints_cifar10")
    parser.add_argument("--log_dir", type=str, default="./logs_cifar10")
    parser.add_argument("--z_dim", type=int, default=128)

    args = parser.parse_args()
    config = get_config_and_setup_dirs(args.config)
    config.z_dim = args.z_dim
    config.num_classes = 10

    handler1 = logging.StreamHandler()
    handler2 = logging.FileHandler(os.path.join(config.log_dir, "stdout.txt"))
    formatter = logging.Formatter(
        "%(levelname)s - %(filename)s - %(asctime)s - %(message)s"
    )
    handler1.setFormatter(formatter)
    handler2.setFormatter(formatter)
    logger = logging.getLogger()
    logger.addHandler(handler1)
    logger.addHandler(handler2)
    logger.setLevel(logging.INFO)
    
    return args, config
    
def main():
    global args, config, device, vae, optimizer, train_iter, test_loader, vgg

    # parser = argparse.ArgumentParser()
    # parser.add_argument("--data_path", type=str, default="./dataset", help="Path to CIFAR-10 dataset")
    # parser.add_argument("--batch_size", type=int, default=128)
    # parser.add_argument("--n_iters", type=int, default=100000)
    # parser.add_argument("--log_freq", type=int, default=5000)
    # parser.add_argument("--n_vis_samples", type=int, default=100)
    # parser.add_argument("--lr", type=float, default=1e-3)
    # parser.add_argument("--ckpt_dir", type=str, default="./checkpoints_cifar10")
    # parser.add_argument("--log_dir", type=str, default="./logs_cifar10")
    # parser.add_argument("--z_dim", type=int, default=128)
    # args = parser.parse_args()

    args, config = parse_args_and_config()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s - %(filename)s - %(asctime)s - %(message)s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vgg = vgg16(weights="IMAGENET1K_V1").features[:9].to(device).eval()
    for p in vgg.parameters():
        p.requires_grad_(False)   # freeze weights

    # config = {
    #     "z_dim": args.z_dim,
    #     "log_dir": args.log_dir,
    #     "ckpt_dir": args.ckpt_dir,
    # }

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    train_dataset = datasets.CIFAR10(root=args.data_path, train=True, transform=transform, download=True)
    test_dataset  = datasets.CIFAR10(root=args.data_path, train=False, transform=transform, download=True)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader  = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    train_iter = cycle(train_loader)

    vae = OneHotCVAE(z_dim=args.z_dim, num_classes=10).to(device)
    optimizer = optim.Adam(vae.parameters(), lr=args.lr)

    logging.info("Starting CIFAR-10 conditional VAE training...")
    train()

    # torch.save({"model": vae.state_dict(), "config": config},
    #            os.path.join(args.ckpt_dir, "ckpt.pt"))
    torch.save({
            "model": vae.state_dict(),
            "config": config
        },
        os.path.join(config.ckpt_dir, "ckpt.pt"))
    logging.info("Checkpoint saved.")


if __name__ == "__main__":
    main()