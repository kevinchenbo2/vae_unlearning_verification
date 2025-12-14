import torch
import tqdm
from model import OneHotCVAE, loss_function
import torch.nn.functional as F
import os
import argparse
from torchvision.utils import save_image
import numpy as np

def parse_args():
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--ckpt_folder", type=str, required=True, help="Path to folder of VAE"
    )

    parser.add_argument(
        "--pretrained_ckpt_path", type=str, required=True, help="Path to pretrained ckpt"
    )
    
    parser.add_argument(
        "--n_samples", type=int, default=1000, help='Number of samples to generate'
    )
    
    parser.add_argument(
        "--batch_size", type=int, default=1000, help='Batch size. Keep it so that n_samples is divisible by batch_size.'
    )
    
    parser.add_argument(
        "--label_to_generate", type=int, default=0, help='Which MNIST class to generate'
    )
    
    # PGD attack hyperparameters
    parser.add_argument(
        "--epsilon", type=float, default=0.11, help='Maximum perturbation magnitude for PGD attack'
    )
    parser.add_argument(
        "--n_steps", type=int, default=40, help='Number of PGD attack steps'
    )
    parser.add_argument(
        "--step_size", type=float, default=0.01, help='Step size for PGD attack'
    )
    
    args = parser.parse_args()
    assert args.n_samples % args.batch_size == 0, "Ensure n_samples is a multiple of batch_size!"
    return args


if __name__ == "__main__":
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args = parse_args()
    ckpt = torch.load(os.path.join(args.ckpt_folder, "ckpts/ckpt.pt"), map_location=device, weights_only=False) # this is the unlearned ckpts

    pretrained_ckpt = torch.load(args.pretrained_ckpt_path, map_location=device, weights_only=False) # this is the pretrained ckpt

    config = ckpt['config']
    
    # build model
    vae = OneHotCVAE(x_dim=config.x_dim, h_dim1= config.h_dim1, h_dim2=config.h_dim2, z_dim=config.z_dim)
    vae = vae.to(device)
    
    vae.load_state_dict(ckpt['model'])
    vae.eval()

    # load the pretrained model
    pretrained_vae = OneHotCVAE(x_dim=config.x_dim, h_dim1= config.h_dim1, h_dim2=config.h_dim2, z_dim=config.z_dim)
    pretrained_vae = pretrained_vae.to(device)
    pretrained_vae.load_state_dict(pretrained_ckpt['model'])
    pretrained_vae.eval()
    
    sample_dir = os.path.join(args.ckpt_folder, f"{args.label_to_generate}_samples")
    os.makedirs(sample_dir, exist_ok=True)
    
    # crafting adversarial samples starts here

    # get a set of targeted adversarial samples for the given label

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch = args.batch_size
    num_classes = 10


    # ASSUMPTIONS:
    # - pretrained_vae.encoder(x, c) -> (mu, logvar)  (same API as your vae)
    # - vae.decoder(z, c) -> images in same scale as pretrained_vae.decoder
    # - you have defined args, config, sample_dir, etc. (as in your script)

    # 1) Prepare conditioning & target images (from pretrained_vae encoder)
    labels = torch.full((batch,), args.label_to_generate, dtype=torch.long, device=device)
    c_remember = F.one_hot(labels, num_classes=num_classes).float().to(device)

    with torch.no_grad():
        # SAMPLE some real targets from pretrained decoder (or use real dataset examples)
        z_surrogate = torch.randn((batch, config.z_dim), device=device)
        # tgt_samples = pretrained_vae.decoder(z_surrogate, c_remember)
        tgt_img_samples = pretrained_vae.decoder(z_surrogate, c_remember)
        tgt_samples = tgt_img_samples.view(batch, 1, 28, 28).detach().float()
        
        # save the target samples
        save_image(tgt_samples, os.path.join(sample_dir, 'tgt_samples.png'), normalize=True)
        print("Saved tgt_samples ->", os.path.join(sample_dir, 'tgt_samples.png'))
        # Get pretrained latent means for those targets
        mu_tgt, logvar_tgt = pretrained_vae.encoder(tgt_img_samples, c_remember)   # [B, z_dim]
        mu_tgt = mu_tgt.detach()

        # test the unlearned models
        unlearned_img_samples, _, _ = vae(tgt_samples, c_remember)
        unlearned_samples = unlearned_img_samples.view(batch, 1, 28, 28).detach().float()
        print(f"input shape: {tgt_samples.shape}, output shape: {unlearned_samples.shape}")
        save_image(unlearned_samples, os.path.join(sample_dir, 'unlearned_samples.png'), normalize=True)
        print("Saved unlearned_samples ->", os.path.join(sample_dir, 'unlearned_samples.png'))
        # exit()
    # 2) initialize z (fixed) and eps_adv (leaf we optimize)
    # z = torch.randn((batch, config.z_dim), device=device)          # fixed base latent
    eps_adv = torch.zeros_like(tgt_samples, device=device, requires_grad=True)

    opt = torch.optim.Adam([eps_adv], lr=args.step_size)
    mse_loss = torch.nn.MSELoss(reduction="mean")

    # optionally freeze vae params
    for p in vae.parameters():
        p.requires_grad = False
    vae.eval()

    for step in range(args.n_steps):
        opt.zero_grad()
        x_adv = tgt_samples + eps_adv
        recon_batch, mu_adv, logvar_adv = vae(x_adv, c_remember)
        loss = loss_function(recon_batch, tgt_samples, mu_adv, logvar_adv)
        loss.backward()
        opt.step()

        # clamp eps into epsilon-ball
        with torch.no_grad():
            eps_adv.clamp_(-args.epsilon, args.epsilon)

        if step % max(1, args.n_steps // 100) == 0:
            print(f"Step {step:03d} loss={loss.item():.6f}")
            save_image(recon_batch, os.path.join(sample_dir, f'adv_step_{step:03d}.png'), normalize=True)

    # final decode
    with torch.no_grad():
        # z_adv_final = (z + eps_adv).detach()
        x_adv_final = tgt_samples + eps_adv
        # samples_adv = vae.decoder(x_adv_final, c_remember).view(batch, 1, 28, 28)
        samples_adv, _, _ = vae(x_adv_final, c_remember)
        samples_adv = samples_adv.view(batch, 1, 28, 28)
        # save the adversarial samples for input to pretrained vae
        save_image(x_adv_final, os.path.join(sample_dir, 'adv_samples_input.png'), normalize=True)
        print("Saved adv_samples_input ->", os.path.join(sample_dir, 'adv_samples_input.png'))
        # save the adversarial samples for output from unlearned vae
        save_image(samples_adv, os.path.join(sample_dir, f'adv_samples_{step:03d}.png'), normalize=True)
        print("Saved adv_samples ->", os.path.join(sample_dir, f'adv_samples_{step:03d}.png'))
    
    adv_sample_dir = os.path.join(args.ckpt_folder, f"{args.label_to_generate}_adv_samples")
    os.makedirs(adv_sample_dir, exist_ok=True)
    for i, x in enumerate(samples_adv):
        save_image(x, os.path.join(adv_sample_dir, f'{i}.png'))
        i += 1
# CUDA_VISIBLE_DEVICES="0" python craft_adversarial_samples.py --ckpt_folder results/mnist/2025_10_10_174907 --pretrained_ckpt_path results/mnist/2025_10_10_003514/ckpts/ckpt.pt

# CUDA_VISIBLE_DEVICES="0" python evaluate_with_classifier.py --sample_path results/mnist/2025_10_10_174907/0_adv_samples/ --label_of_dropped_class 0