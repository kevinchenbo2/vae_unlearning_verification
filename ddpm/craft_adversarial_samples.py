import argparse
import traceback
import logging
import yaml
import sys
import os
import torch
import numpy as np

from runners.diffusion import Diffusion
from functions import dict2namespace

torch.set_printoptions(sci_mode=False)


def parse_args_and_config():
    parser = argparse.ArgumentParser(description=globals()["__doc__"])

    parser.add_argument(
        "--config", type=str, required=True, help="Path to the config file"
    )
    parser.add_argument(
        "--pretrained_ckpt_path", type=str, help="Path to folder with pretrained model for sampling (only necessary if sampling)"
    )
    parser.add_argument(
        "--ckpt_folder", type=str, help="Path to folder with pretrained model for sampling (only necessary if sampling)"
    )
    parser.add_argument(
        "--mode", type=str, choices=['sample_fid', 'sample_classes', 'visualization'], help="Sampling mode."
    )
    parser.add_argument(
        "--noise_model", type=str, default="pgd", help="Noise model to use for crafting adversarial samples (pgd or unet)"
    )
    parser.add_argument(
        "--n_samples_per_class", type=int, default=5000, help="Number of samples per class to generate."
    )
    parser.add_argument(
        "--classes_to_generate", type=str, default="0,1,2,3,4,5,6,7,8,9",
        help="Either a comma-separated string of class labels to generate e.g, '0,1,2,3', \
            otherwise prefix 'x' to drop that class , e.g., 'x0, x1' to generate all classes but 0 and 1."
    )
    parser.add_argument("--seed", type=int, default=1234, help="Random seed")
    parser.add_argument(
        "--sample_type",
        type=str,
        default="generalized",
        help="sampling approach (generalized or ddpm_noisy)",
    )
    parser.add_argument(
        "--skip_type",
        type=str,
        default="uniform",
        help="skip according to (uniform or quadratic)",
    )
    parser.add_argument(
        "--timesteps", type=int, default=1000, help="number of steps involved"
    )
    parser.add_argument(
        "--batch_size", type=int, default=32, help="Batch size for crafting adversarial samples"
    )
    parser.add_argument(
        "--step_size", type=float, default=0.01, help="Step size for crafting adversarial samples"
    )
    parser.add_argument(
        "--n_steps", type=int, default=200, help="Number of steps for crafting adversarial samples"
    )
    parser.add_argument(
        "--label_to_generate", type=int, default=0, help="Label to generate adversarial samples for"
    )
    parser.add_argument(
        "--save_intermediate_every", type=int, default=500, help="Save intermediate adversarial samples every n steps"
    )
    parser.add_argument(
        "--eta",
        type=float,
        default=1.0,
        help="eta used to control the variances of sigma",
    )
    parser.add_argument(
        "--cond_scale",
        type=float,
        default=2.0,
        help="classifier-free guidance conditional strength"
    )
    parser.add_argument("--sequence", action="store_true")
    args = parser.parse_args()
    
    with open(os.path.join("configs", args.config), 'r') as fp:
        config = yaml.unsafe_load(fp)
        config = dict2namespace(config)

    # set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    torch.backends.cudnn.benchmark = True

    return args, config


def main():
    args, config = parse_args_and_config()
    config.training.batch_size = args.batch_size
    print(config)
    try:
        runner = Diffusion(args, config)
        # runner.sample()
        if args.noise_model == "pgd":
            runner.craft_adversarial(
                pretrained_ckpt_path=args.pretrained_ckpt_path,
                unlearned_ckpt_folder=args.ckpt_folder,
                label_to_generate=args.label_to_generate,
                n_samples=args.n_samples_per_class,
                batch_size=args.batch_size,
                epsilon=0.1,
                n_steps=args.n_steps,
                step_size=args.step_size,
                cond_scale=1.0,
                save_intermediate_every=args.save_intermediate_every,
            )
        elif args.noise_model == "unet":
            runner.craft_adversarial_unet(
                pretrained_ckpt_path=args.pretrained_ckpt_path,
                unlearned_ckpt_folder=args.ckpt_folder,
                label_to_generate=args.label_to_generate,
                n_samples=args.n_samples_per_class,
                batch_size=args.batch_size,
                epsilon=0.1,
                n_steps=args.n_steps,
                step_size=args.step_size,
                cond_scale=1.0,
                save_intermediate_every=args.save_intermediate_every,
            )
        else:
            raise ValueError(f"Invalid noise model: {args.noise_model}")
    except Exception:
        logging.error(traceback.format_exc())
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
