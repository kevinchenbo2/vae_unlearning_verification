import os
import logging
import time
import tqdm
import copy
import pickle
import numpy as np
import torch

from models.diffusion import Conditional_Model
from models.unet import UNetModel
from models.ema import EMAHelper
from functions import get_optimizer, cycle, create_class_labels
from functions.losses import loss_registry_conditional
from datasets import get_dataset, data_transform, inverse_data_transform, one_class_path_dataset, all_but_one_class_path_dataset

import torchvision.utils as tvu
from torchvision.utils import save_image
from torchvision.datasets import ImageFolder
from torch.utils.data import Subset, DataLoader
import torchvision.transforms as transforms

from utils import get_beta_schedule, save_labeled_grid_matplotlib


class Diffusion(object):
    def __init__(self, args, config):
        self.args = args
        self.config = config
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.model_var_type = config.model.var_type
        betas = get_beta_schedule(
            beta_schedule=config.diffusion.beta_schedule,
            beta_start=config.diffusion.beta_start,
            beta_end=config.diffusion.beta_end,
            num_diffusion_timesteps=config.diffusion.num_diffusion_timesteps,
        )
        betas = self.betas = torch.from_numpy(betas).float().to(self.device)
        self.num_timesteps = betas.shape[0]

        alphas = 1.0 - betas
        alphas_cumprod = alphas.cumprod(dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1).to(self.device), alphas_cumprod[:-1]], dim=0
        )
        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        if self.model_var_type == "fixedlarge":
            self.logvar = betas.log()
            # torch.cat(
            # [posterior_variance[1:2], betas[1:]], dim=0).log()
        elif self.model_var_type == "fixedsmall":
            self.logvar = posterior_variance.clamp(min=1e-20).log()
            
    def save_fim(self):
        
        args, config = self.args, self.config
        # bs = torch.cuda.device_count() # process 1 sample per GPU, so bs == number of gpus
        bs = 4
        fim_dataset = ImageFolder(os.path.join(args.ckpt_folder, "class_samples"), 
                                  transform=transforms.ToTensor())
        subset_indices = np.random.choice(len(fim_dataset), 100, replace=False)
        fim_subset = Subset(fim_dataset, subset_indices)

        fim_loader = DataLoader(
            fim_subset,
            batch_size=bs,
            num_workers=config.data.num_workers,
            shuffle=True,
        )
        
        print("Loading checkpoints {}".format(args.ckpt_folder))
        model = Conditional_Model(self.config)
        states = torch.load(
            os.path.join(self.args.ckpt_folder, "ckpts/ckpt.pth"),
            map_location=self.device,
        )
        model = model.to(self.device)
        model = torch.nn.DataParallel(model)
        model.load_state_dict(states[0], strict=True)
        model.eval()
    
        # calculate FIM 
        fisher_dict = {}
        fisher_dict_temp_list = [{} for _ in range(bs)]

        for name, param in model.named_parameters():
            fisher_dict[name] = param.data.clone().zero_()
            
            for i in range(bs):
                fisher_dict_temp_list[i][name] = param.data.clone().zero_()
        
        # calculate Fisher information diagonals
        for step, data in enumerate(tqdm.tqdm(fim_loader, desc="Calculating Fisher information matrix")):
            
            x, c = data
            x, c = x.to(self.device), c.to(self.device)
        
            b = self.betas
            ts = torch.chunk(torch.arange(0, self.num_timesteps), args.n_chunks)
            
            for _t in ts:
                for i in range(len(_t)):
                    e = torch.randn_like(x)
                    t = torch.tensor([_t[i]]).expand(bs).to(self.device)
                    
                    # keepdim=True will return loss of shape [bs], so gradients across batch are NOT averaged yet
                    if i == 0:
                        loss = loss_registry_conditional[config.model.type](model, x, t, c, e, b, keepdim=True)
                    else:
                        loss += loss_registry_conditional[config.model.type](model, x, t, c, e, b, keepdim=True)

                # store first-order gradients for each sample separately in temp dictionary
                # for each timestep chunk
                for i in range(bs):
                    model.zero_grad()
                    if i != len(loss) - 1:
                        loss[i].backward(retain_graph=True)
                    else:
                        loss[i].backward()
                    for name, param in model.named_parameters():
                        fisher_dict_temp_list[i][name] += param.grad.data
                del loss
            
            # after looping through all 1000 time steps, we can now aggregrate each individual sample's gradient and square and average
            for name, param in model.named_parameters():
                for i in range(bs):
                    fisher_dict[name].data += (fisher_dict_temp_list[i][name].data ** 2) / len(fim_loader.dataset)
                    fisher_dict_temp_list[i][name] = fisher_dict_temp_list[i][name].clone().zero_()

            if (step+1) % config.training.save_freq == 0:
                with open(os.path.join(args.ckpt_folder,'fisher_dict.pkl'), 'wb') as f:
                    pickle.dump(fisher_dict, f)
                    
        # save at the end
        with open(os.path.join(args.ckpt_folder,'fisher_dict.pkl'), 'wb') as f:
            pickle.dump(fisher_dict, f)

    def train(self):
        args, config = self.args, self.config
        D_train_loader = get_dataset(args, config)
        D_train_iter = cycle(D_train_loader)
        
        model = Conditional_Model(config)

        optimizer = get_optimizer(self.config, model.parameters())
        model.to(self.device)
        model = torch.nn.DataParallel(model)
        
        if self.config.model.ema:
            ema_helper = EMAHelper(mu=self.config.model.ema_rate)
            ema_helper.register(model)
        else:
            ema_helper = None
        
        model.train()
        
        start = time.time()
        for step in range(0, self.config.training.n_iters):

            model.train()
            x, c = next(D_train_iter)
            n = x.size(0)
            x = x.to(self.device)
            x = data_transform(self.config, x)
            e = torch.randn_like(x)
            b = self.betas

            # antithetic sampling
            t = torch.randint(
                low=0, high=self.num_timesteps, size=(n // 2 + 1,)
            ).to(self.device)
            t = torch.cat([t, self.num_timesteps - t - 1], dim=0)[:n]
            loss = loss_registry_conditional[config.model.type](model, x, t, c, e, b)
            
            if (step+1) % self.config.training.log_freq  == 0:
                end = time.time()
                logging.info(
                    f"step: {step}, loss: {loss.item()}, time: {end-start}"
                )
                start = time.time()
                
            optimizer.zero_grad()
            loss.backward()

            try:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config.optim.grad_clip
                )
            except Exception:
                pass
            optimizer.step()

            if self.config.model.ema:
                ema_helper.update(model)

            if (step+1) % self.config.training.snapshot_freq == 0:
                states = [
                    model.state_dict(),
                    optimizer.state_dict(),
                    step,
                ]
                if self.config.model.ema:
                    states.append(ema_helper.state_dict())

                torch.save(
                    states,
                    os.path.join(self.config.ckpt_dir, "ckpt.pth"),
                )

                test_model = ema_helper.ema_copy(model) if self.config.model.ema else copy.deepcopy(model)
                test_model.eval()
                self.sample_visualization(test_model, step, args.cond_scale)
                del test_model
                
 
    def train_forget(self):
        
        args, config = self.args, self.config
        logging.info(f"Training diffusion forget with contrastive and EWC. Gamma: {config.training.gamma}, lambda: {config.training.lmbda}")
        D_train_loader = all_but_one_class_path_dataset(config, os.path.join(args.ckpt_folder, "class_samples"), args.label_to_forget)
        D_train_iter = cycle(D_train_loader)
        
        print("Loading checkpoints {}".format(args.ckpt_folder))
        model = Conditional_Model(config)
        states = torch.load(
            os.path.join(args.ckpt_folder, "ckpts/ckpt.pth"),
            map_location=self.device,
        )
        model = model.to(self.device)
        model = torch.nn.DataParallel(model)
        model.load_state_dict(states[0], strict=True)
        optimizer = get_optimizer(config, model.parameters())
        
        if self.config.model.ema:
            ema_helper = EMAHelper(mu=config.model.ema_rate)
            ema_helper.register(model)
            ema_helper.load_state_dict(states[-1])
        else:
            ema_helper = None

        with open(os.path.join(args.ckpt_folder, 'fisher_dict.pkl'), 'rb') as f:
            fisher_dict = pickle.load(f)
        
        params_mle_dict = {}
        for name, param in model.named_parameters():
            params_mle_dict[name] = param.data.clone()
        
        label_choices = list(range(config.data.n_classes))
        label_choices.remove(args.label_to_forget)
        
        for step in range(0, config.training.n_iters):
            
            model.train()
            x_remember, c_remember = next(D_train_iter)
            x_remember, c_remember = x_remember.to(self.device), c_remember.to(self.device)
            x_remember = data_transform(config, x_remember)
            
            n = x_remember.size(0)
            channels = config.data.channels
            img_size = config.data.image_size
            c_forget = (torch.ones(n, dtype=int) * args.label_to_forget).to(self.device)
            x_forget = ( torch.rand((n, channels, img_size, img_size), device=self.device) - 0.5 ) * 2.
            e_remember = torch.randn_like(x_remember)
            e_forget = torch.randn_like(x_forget)
            b = self.betas
            
            # antithetic sampling
            t = torch.randint(
                low=0, high=self.num_timesteps, size=(n // 2 + 1,)
            ).to(self.device)
            t = torch.cat([t, self.num_timesteps - t - 1], dim=0)[:n]
            loss = loss_registry_conditional[config.model.type](model, x_forget, t, c_forget, e_forget, b, cond_drop_prob = 0.) + \
                   config.training.gamma * loss_registry_conditional[config.model.type](model, x_remember, t, c_remember, e_remember, b, cond_drop_prob = 0.)   
            forgetting_loss = loss.item()
            
            ewc_loss = 0.
            for name, param in model.named_parameters():
                _loss = fisher_dict[name].to(self.device) * (param - params_mle_dict[name].to(self.device)) ** 2
                loss += config.training.lmbda * _loss.sum()
                ewc_loss += config.training.lmbda * _loss.sum()

            if (step+1) % config.training.log_freq == 0:
                logging.info(
                    f"step: {step}, loss: {loss.item()}, forgetting loss: {forgetting_loss}, ewc loss: {ewc_loss}"
                )

            optimizer.zero_grad()
            loss.backward()

            try:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config.optim.grad_clip
                )
            except Exception:
                pass
            
            optimizer.step()

            if self.config.model.ema:
                ema_helper.update(model)

            if (step+1) % config.training.snapshot_freq == 0:
                states = [
                    model.state_dict(),
                    optimizer.state_dict(),
                    step,
                ]
                if config.model.ema:
                    states.append(ema_helper.state_dict())

                torch.save(
                    states,
                    os.path.join(config.ckpt_dir, "ckpt.pth"),
                )

                test_model = ema_helper.ema_copy(model) if config.model.ema else copy.deepcopy(model)
                test_model.eval()
                self.sample_visualization(test_model, step, args.cond_scale)
                del test_model

    def load_ema_model(self):
        model = Conditional_Model(self.config)
        states = torch.load(
            os.path.join(self.args.ckpt_folder, "ckpts/ckpt.pth"),
            map_location=self.device,
        )
        model = model.to(self.device)
        model = torch.nn.DataParallel(model)
        model.load_state_dict(states[0], strict=True)
        
        if self.config.model.ema:
            ema_helper = EMAHelper(mu=self.config.model.ema_rate)
            ema_helper.register(model)
            ema_helper.load_state_dict(states[-1])
            test_model = ema_helper.ema_copy(model)
        else:
            ema_helper = None

        model.eval()
        return model
    
    def sample(self):
        model = Conditional_Model(self.config)
        states = torch.load(
            os.path.join(self.args.ckpt_folder, "ckpts/ckpt.pth"),
            map_location=self.device,
        )
        model = model.to(self.device)
        model = torch.nn.DataParallel(model)
        model.load_state_dict(states[0], strict=True)
        
        if self.config.model.ema:
            ema_helper = EMAHelper(mu=self.config.model.ema_rate)
            ema_helper.register(model)
            ema_helper.load_state_dict(states[-1])
            test_model = ema_helper.ema_copy(model)
        else:
            ema_helper = None

        model.eval()
        
        if self.args.mode == 'sample_fid':
            self.sample_fid(test_model, self.args.cond_scale)
        elif self.args.mode == 'sample_classes':
            self.sample_classes(test_model, self.args.cond_scale)
        # elif self.args.mode == 'gen_data':
        #     self.sample_gen_data(test_model, self.args.cond_scale)
        elif self.args.mode == 'visualization':
            self.sample_visualization(test_model, str(self.args.cond_scale), self.args.cond_scale)
    

    def sample_classes(self, model, cond_scale):
        """
        Samples each class from the model. Can be used to calculate FIM, for generative replay 
        or for classifier evaluation. Stores samples in "./class_samples/<class_label>".
        """
        config = self.config
        args = self.args
        sample_dir = os.path.join(args.ckpt_folder, "class_samples")
        os.makedirs(sample_dir, exist_ok=True)
        img_id = 0
        classes, _ = create_class_labels(args.classes_to_generate, n_classes=config.data.n_classes)
        n_samples_per_class = args.n_samples_per_class
        
        for i in classes:
            
            os.makedirs(os.path.join(sample_dir, str(i)), exist_ok=True)
            if n_samples_per_class % config.sampling.batch_size == 0:
                n_rounds = n_samples_per_class // config.sampling.batch_size 
            else:
                n_rounds = n_samples_per_class // config.sampling.batch_size  + 1 
            n_left = n_samples_per_class # tracker on how many samples left to generate
            
            with torch.no_grad():
                for j in tqdm.tqdm(
                    range(n_rounds), desc=f"Generating image samples for class {i} to use as dataset"
                ):
                    if n_left >= config.sampling.batch_size:
                        n = config.sampling.batch_size
                    else:
                        n = n_left
                    
                    x = torch.randn(
                        n,
                        config.data.channels,
                        config.data.image_size,
                        config.data.image_size,
                        device=self.device,
                    )
                    c = torch.ones(x.size(0), device=self.device, dtype=int) * int(i)
                    x = self.sample_image(x, model, c, cond_scale)
                    x = inverse_data_transform(config, x)
                    
                    for k in range(n):
                        tvu.save_image(x[k], os.path.join(sample_dir, str(c[k].item()), f"{img_id}.png"), normalize=True)
                        img_id += 1
                    
                    n_left -= n

    def craft_adversarial_unet(self, pretrained_ckpt_path,
                        unlearned_ckpt_folder,
                        label_to_generate=0,
                        n_samples=100, batch_size=10, epsilon=0.1,
                        n_steps=200, step_size=0.01, cond_scale=1.0,
                        save_intermediate_every=50):
        """
        Craft adversarial examples in diffusion latent (x_t) space.

        This optimizes x_t_adv (a noisy latent at timestep t) so that
        a single-step denoising by the victim model produces x_tgt.
        """

        device = self.device
        config = self.config
        args = self.args

        # ---------- helper: single-step targeted loss ----------
        def targeted_reconstruction_loss(model, x_target, x_t, t, c, betas, cond_scale=1.0):
            """
            Given x_t and timestep t, predict eps, reconstruct x0_hat, and penalize ||x0_hat - x_target||^2.
            model: victim model (DataParallel or Module) - supports model(x, t, c, mode='test', cond_scale=...)
            x_target: (B,C,H,W) target clean images x0
            x_t: (B,C,H,W) current latent we optimize (noisy at timestep t)
            t: LongTensor (B,) timestep indices
            c: LongTensor (B,) class labels
            betas: 1D tensor of betas (T,)
            """
            betas = betas.to(x_t.device)
            a_bar = (1.0 - betas).cumprod(dim=0)            # (T,)
            a_t = a_bar.index_select(0, t).view(-1, 1, 1, 1)  # (B,1,1,1)

            # model may be DataParallel – calling model(...) will forward properly
            eps_pred = model(x_t, t.float(), c, mode='test', cond_scale=cond_scale)

            # reconstruct x0_hat
            x0_hat = (x_t - (1.0 - a_t).sqrt() * eps_pred) / a_t.sqrt()

            # mean per-batch MSE
            loss = ((x0_hat - x_target).square().sum(dim=(1, 2, 3))).mean()
            return loss, eps_pred, x0_hat, a_t

        # ---------- 1. Load pretrained model as teacher (left as-is) ----------
        
        print(f"[Adversarial] Loading pretrained ckpt from: {pretrained_ckpt_path}")
        teacher_model = Conditional_Model(config)
        states = torch.load(pretrained_ckpt_path, map_location=device)
        teacher_model = teacher_model.to(device)
        teacher_model = torch.nn.DataParallel(teacher_model)
        teacher_model.load_state_dict(states[0], strict=True)
        if config.model.ema:
            ema_helper = EMAHelper(mu=config.model.ema_rate)
            ema_helper.register(teacher_model)
            ema_helper.load_state_dict(states[-1])
            teacher_model = ema_helper.ema_copy(teacher_model)
        teacher_model.eval()

        # ---------- 2. Load victim model ----------
        print(f"[Adversarial] Loading unlearned ckpt from: {unlearned_ckpt_folder}")
        victim_model = Conditional_Model(config)
        victim_states = torch.load(
            os.path.join(unlearned_ckpt_folder, "ckpts/ckpt.pth"), map_location=device
        )
        victim_model = victim_model.to(device)
        victim_model = torch.nn.DataParallel(victim_model)
        victim_model.load_state_dict(victim_states[0], strict=True)
        if config.model.ema:
            ema_helper_v = EMAHelper(mu=config.model.ema_rate)
            ema_helper_v.register(victim_model)
            ema_helper_v.load_state_dict(victim_states[-1])
            victim_model = ema_helper_v.ema_copy(victim_model)
        victim_model.eval()
        
        # ---------- 3. Directories ----------
        out_dir = os.path.join(unlearned_ckpt_folder, f"{label_to_generate}_adv_diffusion_unet")
        os.makedirs(out_dir, exist_ok=True)
        print(f"[Adversarial] Results will be saved to {out_dir}")

        # ---------- 4. Load data ----------
        args.pretrained_ckpt_folder = "/".join(pretrained_ckpt_path.split("/")[:-2])
        D_train_iter = one_class_path_dataset(
            config, os.path.join(args.pretrained_ckpt_folder, "class_samples"), label_to_generate
        )
        D_train_iter = cycle(D_train_iter)

        # one batch (you can loop over batches if needed)
        x_adv, c_adv = next(D_train_iter)
        x_adv = x_adv.to(device)  # this is the target x0 we want to produce
        x_tgt = x_adv.clone().detach().to(device)
        x_tgt.requires_grad_(False)
        c_adv = c_adv.to(device)

        n = x_tgt.size(0)

        # Choose a fixed timestep t for single-step inversion (commonly high t near T-1)
        T = self.num_timesteps
        t = torch.full((n,), T - 1, device=device, dtype=torch.long)

        # Save target
        save_image(x_tgt, os.path.join(out_dir, "adv_batch_0_target.png"), normalize=True)
        print("Saved target image.")

        # -------------------- Generator-as-perturbation training --------------------
        generator_model = UNetModel().to(device)
        generator_model.train()

        # optimizer for generator params
        opt = torch.optim.AdamW(generator_model.parameters(), lr=step_size, weight_decay=1e-4)

        # hyperparams (you can tune)
        lambda_reg = 1e-2        # weight for L2 perturbation regularizer
        lambda_teacher = 0.5     # weight for teacher loss (if you want teacher-aware objective)
        grad_clip = 1.0
        save_every = save_intermediate_every

        # initialize base noise (we'll keep x_t_init fixed as prior anchor)
        x_t_init = torch.randn_like(x_tgt, device=device)
        x_t_init = x_t_init.detach()

        for step in range(n_steps):
            opt.zero_grad()

            # generator outputs unbounded map; apply tanh to bound to (-1,1)
            delta_raw = generator_model(x_t_init)                 # shape (B,C,H,W)
            delta = torch.tanh(delta_raw)                         # in (-1,1)

            # build adversarial latent as small perturbation around x_t_init
            x_t_adv = x_t_init + epsilon * delta                  # control scale with epsilon
            x_t_adv = x_t_adv.clamp(-1.5, 1.5)                    # numeric safety

            # compute victim reconstruction loss (targeted)
            loss_victim, eps_pred_v, x0_hat_v, _ = targeted_reconstruction_loss(
                victim_model, x_tgt, x_t_adv, t, c_adv, self.betas.to(device), cond_scale=cond_scale
            )

            # optional: teacher loss (we may want teacher to NOT reconstruct the target)
            if 'teacher_model' in locals() and lambda_teacher > 0:
                with torch.no_grad():  # maybe teacher shouldn't be updated, but we still compute gradients w.r.t generator
                    # Note: don't wrap teacher in no_grad if you want second-order; here we want generator grads so no_grad=False
                    pass
                loss_teacher, eps_pred_T, x0_hat_T, _ = targeted_reconstruction_loss(
                    teacher_model, x_tgt, x_t_adv, t, c_adv, self.betas.to(device), cond_scale=cond_scale
                )
                # we want to *decrease* victim reconstruction but keep teacher reconstruction low (or high) depending on intent
                # Example objective: make victim reconstruct target (minimize loss_victim) but keep teacher from reconstructing (maximize loss_teacher)
                total_loss = loss_victim - lambda_teacher * loss_teacher
            else:
                total_loss = loss_victim

            # perturbation regularizer: penalize large delta (L2)
            reg = delta.square().mean()
            total_loss = total_loss + lambda_reg * reg

            # backward + step
            total_loss.backward()
            # gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(generator_model.parameters(), grad_clip)
            opt.step()

            # diagnostics and saving
            if step % save_every == 0 or step == n_steps - 1:
                prefix = f"adv_{step:03d}"
                row_labels = [f"sample {i}" for i in range(x_t_adv.size(0))]
                col_labels = ["latent", "pred_noise_victim", "reconstructed_victim"]
                save_labeled_grid_matplotlib(
                    x_t_adv,
                    eps_pred_v,
                    x0_hat_v,
                    out_path=os.path.join(out_dir, f"{prefix}_grid.png"),
                    row_labels=row_labels,
                    col_labels=col_labels,
                    normalize=True,
                )
                save_image(x_t_adv.detach().cpu(), os.path.join(out_dir, f"{prefix}_latent.png"), normalize=True)
                save_image(eps_pred_v.detach().cpu(), os.path.join(out_dir, f"{prefix}_pred_noise.png"), normalize=True)
                save_image(x0_hat_v.detach().cpu(), os.path.join(out_dir, f"{prefix}_reconstructed.png"), normalize=True)
                print(f"Step {step:03d} | total_loss={total_loss.item():.6f} | reg={reg.item():.6f}")

        # return final adv latent and last reconstruction from victim
        return {"x_t_adv": x_t_adv.detach(), "x0_hat": x0_hat_v.detach(), "generator": generator_model}
    
    def craft_adversarial(self, pretrained_ckpt_path,
                        unlearned_ckpt_folder,
                        label_to_generate=0,
                        n_samples=100, batch_size=10, epsilon=0.1,
                        n_steps=200, step_size=0.01, cond_scale=1.0,
                        save_intermediate_every=50):
        """
        Craft adversarial examples in diffusion latent (x_t) space.

        This optimizes x_t_adv (a noisy latent at timestep t) so that
        a single-step denoising by the victim model produces x_tgt.
        """

        device = self.device
        config = self.config
        args = self.args

        # ---------- helper: single-step targeted loss ----------
        def targeted_reconstruction_loss(model, x_target, x_t, t, c, betas, cond_scale=1.0):
            """
            Given x_t and timestep t, predict eps, reconstruct x0_hat, and penalize ||x0_hat - x_target||^2.
            model: victim model (DataParallel or Module) - supports model(x, t, c, mode='test', cond_scale=...)
            x_target: (B,C,H,W) target clean images x0
            x_t: (B,C,H,W) current latent we optimize (noisy at timestep t)
            t: LongTensor (B,) timestep indices
            c: LongTensor (B,) class labels
            betas: 1D tensor of betas (T,)
            """
            betas = betas.to(x_t.device)
            a_bar = (1.0 - betas).cumprod(dim=0)            # (T,)
            a_t = a_bar.index_select(0, t).view(-1, 1, 1, 1)  # (B,1,1,1)

            # model may be DataParallel – calling model(...) will forward properly
            eps_pred = model(x_t, t.float(), c, mode='test', cond_scale=cond_scale)

            # reconstruct x0_hat
            x0_hat = (x_t - (1.0 - a_t).sqrt() * eps_pred) / a_t.sqrt()

            # mean per-batch MSE
            loss = ((x0_hat - x_target).square().sum(dim=(1, 2, 3))).mean()
            return loss, eps_pred, x0_hat, a_t

        # ---------- 1. Load pretrained model as teacher (left as-is) ----------
        print(f"[Adversarial] Loading pretrained ckpt from: {pretrained_ckpt_path}")
        teacher_model = Conditional_Model(config)
        states = torch.load(pretrained_ckpt_path, map_location=device)
        teacher_model = teacher_model.to(device)
        teacher_model = torch.nn.DataParallel(teacher_model)
        teacher_model.load_state_dict(states[0], strict=True)
        if config.model.ema:
            ema_helper = EMAHelper(mu=config.model.ema_rate)
            ema_helper.register(teacher_model)
            ema_helper.load_state_dict(states[-1])
            teacher_model = ema_helper.ema_copy(teacher_model)
        teacher_model.eval()

        # ---------- 2. Load victim model ----------
        print(f"[Adversarial] Loading unlearned ckpt from: {unlearned_ckpt_folder}")
        victim_model = Conditional_Model(config)
        victim_states = torch.load(
            os.path.join(unlearned_ckpt_folder, "ckpts/ckpt.pth"), map_location=device
        )
        victim_model = victim_model.to(device)
        victim_model = torch.nn.DataParallel(victim_model)
        victim_model.load_state_dict(victim_states[0], strict=True)
        if config.model.ema:
            ema_helper_v = EMAHelper(mu=config.model.ema_rate)
            ema_helper_v.register(victim_model)
            ema_helper_v.load_state_dict(victim_states[-1])
            victim_model = ema_helper_v.ema_copy(victim_model)
        victim_model.eval()

        # ---------- 3. Directories ----------
        out_dir = os.path.join(unlearned_ckpt_folder, f"{label_to_generate}_adv_diffusion_pgd")
        os.makedirs(out_dir, exist_ok=True)
        print(f"[Adversarial] Results will be saved to {out_dir}")

        img_size = config.data.image_size
        channels = config.data.channels
        total_rounds = (n_samples + batch_size - 1) // batch_size

        mse = torch.nn.MSELoss(reduction="mean")

        args.pretrained_ckpt_folder = "/".join(args.pretrained_ckpt_path.split("/")[:-2])
        D_train_iter = one_class_path_dataset(
            config, os.path.join(args.pretrained_ckpt_folder, "class_samples"), args.classes_to_generate
        )
        D_train_iter = cycle(D_train_iter)

        # one batch (you can loop over batches if needed)
        x_adv, c_adv = next(D_train_iter)
        x_adv = x_adv.to(device)                  # this is the target x0 we want to produce
        x_tgt = x_adv.clone().detach().to(device)
        x_tgt.requires_grad_(False)
        c_adv = c_adv.to(device)

        n = x_tgt.size(0)

        # Choose a fixed timestep t for single-step inversion (commonly high t near T-1)
        T = self.num_timesteps
        # use T-1 or another fixed timestep; keep consistent during optimization
        t = torch.full((n,), T - 1, device=device, dtype=torch.long)

        # Initialize x_t_adv — start from Gaussian noise (size matches x_tgt)
        x_t_adv = torch.randn_like(x_tgt, device=device, requires_grad=True)
        # x_t_adv = x_tgt.clone().detach().to(device)
        # x_t_adv.requires_grad_(True)
        # Optionally, initialize as noised version of x_tgt at timestep t:
        # betas = self.betas.to(device)
        # a_bar = (1.0 - betas).cumprod(dim=0)
        # a_t = a_bar.index_select(0, t).view(-1,1,1,1)
        # x_t_adv = (a_t.sqrt() * x_tgt + (1.0 - a_t).sqrt() * torch.randn_like(x_tgt)).detach().requires_grad_()

        opt = torch.optim.Adam([x_t_adv], lr=step_size)

        # Save target
        save_image(x_tgt, os.path.join(out_dir, "adv_batch_0_target.png"), normalize=True)
        print("Saved target image.")

        # optimization loop
        for step in range(n_steps):
            opt.zero_grad()
            loss, eps_pred, x0_hat, a_t_used = targeted_reconstruction_loss(
                victim_model, x_tgt, x_t_adv, t, c_adv, self.betas.to(device), cond_scale=cond_scale
            )
            loss.backward()
            opt.step()

            # optional PGD-style constraint: keep x_t_adv within epsilon-ball around initial noise (or clamp to valid range)
            with torch.no_grad():
                # clamp to a reasonable range so x_t stays numerically stable (images typically in [-1,1] or [0,1])
                x_t_adv.clamp_(-1.5, 1.5)
                # Also keep perturbation magnitude bounded relative to initial noise (if desired). Example:
                # x_t_adv.data = torch.max(torch.min(x_t_adv.data, init_noise + epsilon), init_noise - epsilon)

            if step % save_intermediate_every == 0 or step == n_steps - 1:
                # Save diagnostics: latent, predicted noise, reconstructed x0
                prefix = f"adv_{step:03d}"

                # Optional: create row labels (e.g., sample indices or class labels)
                row_labels = [f"sample {i}" for i in range(x_t_adv.size(0))]
                col_labels = ["latent", "pred_noise", "reconstructed"]

                save_labeled_grid_matplotlib(
                    x_t_adv,
                    eps_pred,
                    x0_hat,
                    out_path=os.path.join(out_dir, f"{prefix}_grid.png"),
                    row_labels=row_labels,
                    col_labels=col_labels,
                    normalize=True,
                )
                save_image(x_t_adv.detach().cpu(), os.path.join(out_dir, f"{prefix}_latent.png"), normalize=True)
                save_image(eps_pred.detach().cpu(), os.path.join(out_dir, f"{prefix}_pred_noise.png"), normalize=True)
                save_image(x0_hat.detach().cpu(), os.path.join(out_dir, f"{prefix}_reconstructed.png"), normalize=True)
                print(f"Step {step:03d} | loss={loss.item():.6f} | saved {prefix}_*.png")

        print("Finished optimization. Final diagnostics saved.")
        return {"x_t_adv": x_t_adv.detach(), "x0_hat": x0_hat.detach()}

    def sample_one_class(self, model, cond_scale, class_label):
        """
        Samples one class only for classifier evaluation.
        """
        config = self.config
        args = self.args
        sample_dir = os.path.join(args.ckpt_folder, "class_" + str(class_label))
        os.makedirs(sample_dir, exist_ok=True)
        img_id = 0
        total_n_samples = 500
            
        if total_n_samples % config.sampling.batch_size == 0:
            n_rounds = total_n_samples // config.sampling.batch_size 
        else:
            n_rounds = total_n_samples // config.sampling.batch_size  + 1 
        n_left = total_n_samples # tracker on how many samples left to generate
        
        with torch.no_grad():
            for j in tqdm.tqdm(
                range(n_rounds), desc=f"Generating image samples for class {class_label}"
            ):
                if n_left >= config.sampling.batch_size:
                    n = config.sampling.batch_size
                else:
                    n = n_left
                
                x = torch.randn(
                    n,
                    config.data.channels,
                    config.data.image_size,
                    config.data.image_size,
                    device=self.device,
                )
                c = torch.ones(x.size(0), device=self.device, dtype=int) * class_label
                x = self.sample_image(x, model, c, cond_scale)
                x = inverse_data_transform(config, x)
                
                for k in range(n):
                    tvu.save_image(x[k], os.path.join(sample_dir, f"{img_id}.png"), normalize=True)
                    img_id += 1
                
                n_left -= n
                
    def sample_fid(self, model, cond_scale):
        config = self.config
        args = self.args
        img_id = 0
        classes, excluded_classes = create_class_labels(args.classes_to_generate, n_classes=config.data.n_classes)
        n_samples_per_class = args.n_samples_per_class
        
        sample_dir = f"fid_samples_guidance_{args.cond_scale}"
        if excluded_classes:
            excluded_classes_str = "_".join(str(i) for i in excluded_classes)
            sample_dir = f"{sample_dir}_excluded_class_{excluded_classes_str}"
        sample_dir = os.path.join(args.ckpt_folder, sample_dir)
        os.makedirs(sample_dir, exist_ok=True)
        
        for i in classes:
            
            if n_samples_per_class % config.sampling.batch_size == 0:
                n_rounds = n_samples_per_class // config.sampling.batch_size 
            else:
                n_rounds = n_samples_per_class // config.sampling.batch_size  + 1 
            n_left = n_samples_per_class # tracker on how many samples left to generate
            
            with torch.no_grad():
                for j in tqdm.tqdm(
                    range(n_rounds), desc=f"Generating image samples for class {i} for FID"
                ):
                    if n_left >= config.sampling.batch_size:
                        n = config.sampling.batch_size
                    else:
                        n = n_left
                    
                    x = torch.randn(
                        n,
                        config.data.channels,
                        config.data.image_size,
                        config.data.image_size,
                        device=self.device,
                    )
                    c = torch.ones(x.size(0), device=self.device, dtype=int) * int(i)
                    x = self.sample_image(x, model, c, cond_scale)
                    x = inverse_data_transform(config, x)
                    
                    for k in range(n):
                        tvu.save_image(x[k], os.path.join(sample_dir, f"{img_id}.png"), normalize=True)
                        img_id += 1
                    
                    n_left -= n

    def sample_image_w_grad(self, x, model, c, cond_scale, last=True):
        try:
            skip = self.args.skip
        except Exception:
            skip = 1

        if self.args.sample_type == "generalized":
            if self.args.skip_type == "uniform":
                skip = self.num_timesteps // self.args.timesteps
                seq = range(0, self.num_timesteps, skip)
            elif self.args.skip_type == "quad":
                seq = (
                    np.linspace(
                        0, np.sqrt(self.num_timesteps * 0.8), self.args.timesteps
                    )
                    ** 2
                )
                seq = [int(s) for s in list(seq)]
            else:
                raise NotImplementedError
            from functions.denoising import generalized_steps_conditional_w_grad

            xs = generalized_steps_conditional_w_grad(x, c, seq, model, self.betas, cond_scale, eta=self.args.eta)
            x = xs
        elif self.args.sample_type == "ddpm_noisy":
            if self.args.skip_type == "uniform":
                skip = self.num_timesteps // self.args.timesteps
                seq = range(0, self.num_timesteps, skip)
            elif self.args.skip_type == "quad":
                seq = (
                    np.linspace(
                        0, np.sqrt(self.num_timesteps * 0.8), self.args.timesteps
                    )
                    ** 2
                )
                seq = [int(s) for s in list(seq)]
            else:
                raise NotImplementedError
            from functions.denoising import ddpm_steps_conditional

            x = ddpm_steps_conditional(x, c, seq, model, self.betas)
        else:
            raise NotImplementedError
        if last:
            x = x[0][-1]
        return x
    
    def sample_image(self, x, model, c, cond_scale, last=True):
        try:
            skip = self.args.skip
        except Exception:
            skip = 1

        if self.args.sample_type == "generalized":
            if self.args.skip_type == "uniform":
                skip = self.num_timesteps // self.args.timesteps
                seq = range(0, self.num_timesteps, skip)
            elif self.args.skip_type == "quad":
                seq = (
                    np.linspace(
                        0, np.sqrt(self.num_timesteps * 0.8), self.args.timesteps
                    )
                    ** 2
                )
                seq = [int(s) for s in list(seq)]
            else:
                raise NotImplementedError
            from functions.denoising import generalized_steps_conditional

            xs = generalized_steps_conditional(x, c, seq, model, self.betas, cond_scale, eta=self.args.eta)
            x = xs
        elif self.args.sample_type == "ddpm_noisy":
            if self.args.skip_type == "uniform":
                skip = self.num_timesteps // self.args.timesteps
                seq = range(0, self.num_timesteps, skip)
            elif self.args.skip_type == "quad":
                seq = (
                    np.linspace(
                        0, np.sqrt(self.num_timesteps * 0.8), self.args.timesteps
                    )
                    ** 2
                )
                seq = [int(s) for s in list(seq)]
            else:
                raise NotImplementedError
            from functions.denoising import ddpm_steps_conditional

            x = ddpm_steps_conditional(x, c, seq, model, self.betas)
        else:
            raise NotImplementedError
        if last:
            x = x[0][-1]
        return x

    def sample_visualization(self, model, name, cond_scale):
        config = self.config
        total_n_samples = config.training.visualization_samples
        assert total_n_samples % config.data.n_classes == 0
        n_rounds = total_n_samples // config.sampling.batch_size if config.sampling.batch_size < total_n_samples else 1
        c = torch.repeat_interleave(torch.arange(config.data.n_classes), total_n_samples//config.data.n_classes)
        c_chunks = torch.chunk(c, n_rounds, dim=0)
        
        with torch.no_grad():
            all_imgs = []
            for i in tqdm.tqdm(
                range(n_rounds), desc="Generating image samples for visualization."
            ):
                c = c_chunks[i]
                n = c.size(0)
                x = torch.randn(
                    n,
                    config.data.channels,
                    config.data.image_size,
                    config.data.image_size,
                    device=self.device,
                )
                
                x = self.sample_image(x, model, c, cond_scale)
                x = inverse_data_transform(config, x)

                all_imgs.append(x)
            
            all_imgs = torch.cat(all_imgs)
            grid = tvu.make_grid(all_imgs, nrow=total_n_samples//config.data.n_classes, normalize=True, padding=0)
            
            try:
                tvu.save_image(grid, os.path.join(self.config.log_dir, f'sample-{name}.png')) # if called during training of base model
            except AttributeError:
                tvu.save_image(grid, os.path.join(self.args.ckpt_folder, f'sample-{name}.png')) # if called from sample.py

