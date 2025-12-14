import torch


def noise_estimation_loss(model,
                          x0: torch.Tensor,
                          t: torch.LongTensor,
                          e: torch.Tensor,
                          b: torch.Tensor, keepdim=False):
    a = (1-b).cumprod(dim=0).index_select(0, t).view(-1, 1, 1, 1)
    x = x0 * a.sqrt() + e * (1.0 - a).sqrt()
    output = model(x, t.float())
    if keepdim:
        return (e - output).square().sum(dim=(1, 2, 3))
    else:
        return (e - output).square().sum(dim=(1, 2, 3)).mean(dim=0)
    
def noise_estimation_loss_conditional(model,
                          x0: torch.Tensor,
                          t: torch.LongTensor,
                          c: torch.LongTensor,
                          e: torch.Tensor,
                          b: torch.Tensor,
                          cond_drop_prob = 0.1, 
                          keepdim=False):
    a = (1-b).cumprod(dim=0).index_select(0, t).view(-1, 1, 1, 1)
    x = x0 * a.sqrt() + e * (1.0 - a).sqrt()
    output = model(x, t.float(), c, cond_drop_prob = cond_drop_prob, mode='train')
    if keepdim:
        return (e - output).square().sum(dim=(1, 2, 3))
    else:
        return (e - output).square().sum(dim=(1, 2, 3)).mean(dim=0)


def targeted_reconstruction_loss(
    model,
    x_target: torch.Tensor,   # desired x0
    x_t: torch.Tensor,        # current noisy / latent variable we optimize
    t: torch.LongTensor,      # timestep index per sample
    c: torch.LongTensor,      # class condition
    betas: torch.Tensor,      # diffusion betas (T,)
    cond_scale: float = 1.0,
):
    """
    Given current x_t, predict eps, reconstruct x0_hat, and penalize ||x0_hat - x_target||^2.
    This is a *single-step* targeted inversion objective.
    """
    device = x_t.device
    betas = betas.to(device)

    # Compute alpha_bar_t
    a_bar = (1.0 - betas).cumprod(dim=0)              # (T,)
    a_t = a_bar.index_select(0, t).view(-1, 1, 1, 1)  # (B,1,1,1)

    # Predict noise at this timestep
    # use test mode with cond_scale (classifier-free guidance)
    eps_pred = model(x_t, t.float(), c, mode='test', cond_scale=cond_scale)

    # Reconstruct predicted clean image x0 from x_t and eps_pred:
    # x_t = sqrt(a_t) * x0 + sqrt(1 - a_t) * eps  ->
    # x0_hat = (x_t - sqrt(1-a_t)*eps_pred)/sqrt(a_t)
    x0_hat = (x_t - (1.0 - a_t).sqrt() * eps_pred) / a_t.sqrt()

    # Targeted objective: make x0_hat close to x_target
    loss = (x0_hat - x_target).square().sum(dim=(1, 2, 3)).mean()
    return loss


loss_registry = {
    'simple': noise_estimation_loss,
}

loss_registry_conditional = {
    'simple': noise_estimation_loss_conditional,
}