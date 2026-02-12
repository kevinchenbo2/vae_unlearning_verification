import torch
import torch.optim as optim
import torch.nn.functional as F
import torch.autograd as autograd
from torchvision.utils import save_image, make_grid
import pickle
from model import OneHotCVAE, loss_function
from utils import setup_dirs
import os
import argparse
import logging
import copy
import numpy as np


def parse_args_and_ckpt():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ckpt_folder", type=str, required=True, help="Path to folder of original VAE"
    )

    parser.add_argument(
        "--label_to_drop", type=int, default=0, help='Which MNIST class to drop'
    )

    parser.add_argument(
        "--lmbda", type=float, default = 100, help = "Lambda hyperparameter for EWC term in loss"
    )

    parser.add_argument(
        "--gamma", type=float, default = 1, help = "Gamma hyperparameter for contrastive term in loss (left at 1 in main paper)"
    )

    parser.add_argument(
        "--n_iters", type=int, default=10000, help="Number of iterations"
    )

    parser.add_argument(
        "--log_freq", type=int, default = 200, help='Logging frequency while training'
    )

    parser.add_argument(
        "--n_vis_samples", type=int, default=100, help='Number of samples to visualize while logging'
    )

    parser.add_argument(
        "--lr", type=float, default=1e-4, help='Learning rate'
    )

    parser.add_argument(
        "--batch_size", type=int, default=256, help='Batch size for training'
    )

    # Adversarial training arguments
    parser.add_argument(
        "--adv_epsilon", type=float, default=0.11, help='L-inf perturbation budget for adversarial training'
    )
    parser.add_argument(
        "--adv_steps", type=int, default=7, help='Number of PGD inner-loop steps'
    )
    parser.add_argument(
        "--adv_step_size", type=float, default=0.02, help='PGD step size'
    )
    parser.add_argument(
        "--adv_weight", type=float, default=1.0, help='Weight on adversarial corruption loss'
    )
    parser.add_argument(
        "--adv_start_iter", type=int, default=0, help='Iteration to begin adversarial training (warm-up)'
    )
    parser.add_argument(
        "--use_adv_training", action='store_true', help='Enable adversarial training'
    )

    args = parser.parse_args()
    ckpt = torch.load(os.path.join(args.ckpt_folder, "ckpts/ckpt.pt"), map_location=device, weights_only=False)
    old_config = ckpt['config']
    new_config = setup_dirs(copy.deepcopy(old_config))

    handler1 = logging.StreamHandler()
    handler2 = logging.FileHandler(os.path.join(new_config.log_dir, "stdout.txt"))
    formatter = logging.Formatter(
        "%(levelname)s - %(filename)s - %(asctime)s - %(message)s"
    )
    handler1.setFormatter(formatter)
    handler2.setFormatter(formatter)
    logger = logging.getLogger()
    logger.addHandler(handler1)
    logger.addHandler(handler2)
    logger.setLevel(logging.INFO)

    return args, ckpt, old_config, new_config


def train():

    vae_clone = copy.deepcopy(vae)
    vae_clone.eval()

    label_choices = list(range(10))
    label_choices.remove(args.label_to_drop)

    vae.train()
    train_loss = 0
    forgetting_loss = 0
    ewc_loss = 0
    adv_loss_accum = 0

    for step in range(0, args.n_iters):

        # --- A: Same as original SA ---
        c_remember = torch.from_numpy(np.random.choice(label_choices, size=args.batch_size)).to(device)
        c_remember = F.one_hot(c_remember, 10)
        z_remember = torch.randn((args.batch_size, new_config.z_dim)).to(device)

        c_forget = (torch.ones(args.batch_size, dtype=int) * args.label_to_drop).to(device)
        c_forget = F.one_hot(c_forget, 10)
        out_forget = torch.rand((args.batch_size, 1, 28, 28)).to(device)

        with torch.no_grad():
            out_remember = vae_clone.decoder(z_remember, c_remember).view(-1, 1, 28, 28)

        # --- B: PGD inner loop (only when use_adv_training and step >= adv_start_iter) ---
        x_adv_final = None
        if args.use_adv_training and step >= args.adv_start_iter:
            # Generate seed images from frozen clone conditioned on forget class
            with torch.no_grad():
                z_seed = torch.randn((args.batch_size, new_config.z_dim)).to(device)
                seed_images = vae_clone.decoder(z_seed, c_forget).view(-1, 1, 28, 28)

            # Freeze VAE params during inner loop
            for p in vae.parameters():
                p.requires_grad_(False)
            vae.eval()

            eps_adv = torch.zeros_like(seed_images, requires_grad=True)
            for pgd_step in range(args.adv_steps):
                x_adv = (seed_images + eps_adv).clamp(0, 1)
                recon_adv, mu_adv, logvar_adv = vae(x_adv, c_forget)
                # Minimize reconstruction loss = find perturbations that make VAE reconstruct well
                inner_loss = loss_function(recon_adv, seed_images.view(-1, 784), mu_adv, logvar_adv)
                grad = autograd.grad(inner_loss, eps_adv)[0]
                eps_adv = (eps_adv - args.adv_step_size * grad.sign()).clamp(-args.adv_epsilon, args.adv_epsilon)
                eps_adv = eps_adv.detach().requires_grad_(True)

            x_adv_final = (seed_images + eps_adv).clamp(0, 1).detach()

            # Restore VAE to train mode with gradients
            for p in vae.parameters():
                p.requires_grad_(True)
            vae.train()

        # --- C: Compute losses ---
        optimizer.zero_grad()

        # C1: Standard corruption loss (same as original)
        recon_batch, mu, log_var = vae(out_forget, c_forget)
        loss = loss_function(recon_batch, out_forget, mu, log_var)

        # C2: Adversarial corruption loss (only when adversarial training is active)
        if x_adv_final is not None:
            noise_target = torch.rand((args.batch_size, 1, 28, 28)).to(device)
            recon_adv, mu_adv, logvar_adv = vae(x_adv_final, c_forget)
            adv_corruption_loss = loss_function(recon_adv, noise_target, mu_adv, logvar_adv)
            loss += args.adv_weight * adv_corruption_loss
            adv_loss_accum += adv_corruption_loss.item() / args.log_freq

        # C3: Retain loss (same as original)
        recon_batch, mu, log_var = vae(out_remember, c_remember)
        loss += args.gamma * loss_function(recon_batch, out_remember, mu, log_var)

        forgetting_loss += loss / args.log_freq

        # C4: EWC loss (same as original)
        for n, p in vae.named_parameters():
            _loss = fisher_dict[n].to(device) * (p - params_mle_dict[n].to(device)) ** 2
            loss += args.lmbda * _loss.sum()
            ewc_loss += args.lmbda * _loss.sum() / args.log_freq

        loss.backward()
        train_loss += loss.item() / args.log_freq
        optimizer.step()

        if (step+1) % args.log_freq == 0:
            logging.info('Train Step: {} ({:.0f}%)\t Avg Train Loss Per Batch: {:.6f}'.format(
                step, 100. * step / args.n_iters, train_loss))
            logging.info('Avg Forgetting Loss Per Batch: {:.6f}\t Avg EWC Loss Per Batch: {:.6f}'.format(
                forgetting_loss, ewc_loss
            ))
            if args.use_adv_training and step >= args.adv_start_iter:
                logging.info('Avg Adversarial Corruption Loss Per Batch: {:.6f}'.format(adv_loss_accum))
            sample(step)
            train_loss = 0
            forgetting_loss = 0
            ewc_loss = 0
            adv_loss_accum = 0


def sample(step):
    vae.eval()
    with torch.no_grad():
        z = torch.randn((args.n_vis_samples, new_config.z_dim)).to(device)
        c = torch.repeat_interleave(torch.arange(10), args.n_vis_samples//10).to(device)
        c = F.one_hot(c, 10)

        out = vae.decoder(z, c).view(-1, 1, 28, 28)

        grid = make_grid(out, nrow = args.n_vis_samples//10)
        save_image(grid, os.path.join(new_config.log_dir, "step_" + str(step) + ".png"))
    vae.train()


if __name__ == "__main__":

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args, ckpt, old_config, new_config = parse_args_and_ckpt()
    logging.info(f"CVAE forgetting training (adversarial={args.use_adv_training}).")
    logging.info(f"Digit to drop: {args.label_to_drop}, lambda: {args.lmbda}, gamma: {args.gamma}")
    if args.use_adv_training:
        logging.info(f"Adversarial params: epsilon={args.adv_epsilon}, steps={args.adv_steps}, "
                     f"step_size={args.adv_step_size}, weight={args.adv_weight}, start_iter={args.adv_start_iter}")

    # build model
    vae = OneHotCVAE(x_dim=new_config.x_dim, h_dim1= new_config.h_dim1, h_dim2=new_config.h_dim2, z_dim=new_config.z_dim)
    vae = vae.to(device)

    vae.load_state_dict(ckpt['model'])
    vae.train()

    params_mle_dict = {}
    for name, param in vae.named_parameters():
        params_mle_dict[name] = param.data.clone()

    with open(os.path.join(old_config.exp_root_dir, 'fisher_dict.pkl'), 'rb') as f:
        fisher_dict = pickle.load(f)

    optimizer = optim.Adam(vae.parameters(), lr=args.lr)

    train()
    torch.save({
            "model": vae.state_dict(),
            "config": new_config
        },
        os.path.join(new_config.ckpt_dir, "ckpt.pt"))
