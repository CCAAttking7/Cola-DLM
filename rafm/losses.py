"""
Flow Matching loss and RAFM anchor loss.

FM loss:  L_FM = E_t,z [ || v_psi(z_t, t; history) - (z_1 - z_0) ||^2 ]
Anchor:   L_anchor = (1/K) Σ_b Σ_t w(t) * || mean(x̂_0^(b,t)) - Enc(step_b) ||^2

where:
  z_t = (1-t) * z_0 + t * z_1          (linear interpolation path)
  v_target = z_1 - z_0                  (target velocity)
  x̂_0 = z_t - t * v_pred              (x-prediction from velocity)
"""

import torch
import torch.nn.functional as F


def sample_noise_and_t(z_0: torch.Tensor, seed: int = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample noise z_1 ~ N(0,I) and timesteps t ~ Uniform(0,1).

    Args:
        z_0: (L_total, latent_dim) — clean latents in NA form

    Returns:
        z_1: (L_total, latent_dim) — Gaussian noise
        t:   (L_total,)             — per-token timesteps
    """
    if seed is not None:
        generator = torch.Generator(device=z_0.device).manual_seed(seed)
        z_1 = torch.randn(z_0.shape, device=z_0.device, generator=generator)
    else:
        z_1 = torch.randn_like(z_0)
    t = torch.rand(z_0.shape[0], device=z_0.device, dtype=z_0.dtype)
    return z_1, t


def compute_z_t(z_0: torch.Tensor, z_1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Linear interpolation path: z_t = (1-t) * z_0 + t * z_1.

    Args:
        z_0, z_1: (L, d)
        t:        (L,) or scalar

    Returns:
        z_t: (L, d)
    """
    t = t.view(-1, 1)  # (L, 1)
    return (1 - t) * z_0 + t * z_1


def fm_loss(
    v_pred: torch.Tensor,
    z_0: torch.Tensor,
    z_1: torch.Tensor,
) -> torch.Tensor:
    """Standard Flow Matching MSE loss.

    Args:
        v_pred: (L, d) — DiT-predicted velocity
        z_0:    (L, d) — clean latent
        z_1:    (L, d) — noise sample

    Returns:
        scalar loss
    """
    v_target = z_1 - z_0
    return F.mse_loss(v_pred, v_target)


def compute_x0_hat(
    z_t: torch.Tensor,
    v_pred: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    """Compute x-prediction from velocity: x̂_0 = z_t - t * v_pred.

    Args:
        z_t:    (L, d) — noisy latent at time t
        v_pred: (L, d) — predicted velocity
        t:      (L,)   — timestep

    Returns:
        x̂_0: (L, d) — estimated clean latent
    """
    t = t.view(-1, 1)
    return z_t - t * v_pred


def anchor_loss(
    v_pred: torch.Tensor,
    z_t: torch.Tensor,
    t: torch.Tensor,
    txt_shape: torch.LongTensor,
    step_latents_batch: list[list[torch.Tensor]],
    n_cot_blocks_batch: list[int],
    anchor_times: list[float] = None,
    time_kernel_sigma: float = 0.05,
) -> torch.Tensor:
    """RAFM anchor loss: constrain intermediate x-predictions near CoT step encodings.

    For each sample, for each CoT block b:
      - Compute x̂_0^(b,t) at sampled time t
      - Mean pool over block dimension
      - MSE distance to Enc(step_b)

    Time weighting: w(t) = exp(-(t-0.5)^2 / sigma^2), emphasizes mid-trajectory.

    Args:
        v_pred:           (L_total, d) — velocity prediction
        z_t:              (L_total, d) — noisy latent
        t:                (L_total,)   — per-token timesteps
        txt_shape:        (B_total, 1) — per-block lengths (all = block_size)
        step_latents_batch: list[list[Tensor(d,)]] — per-sample step anchors
        n_cot_blocks_batch: list[int]              — CoT block count per sample
        anchor_times:      target timesteps for anchor (if None, use actual t)
        time_kernel_sigma: Gaussian kernel width for w(t)

    Returns:
        scalar loss (0 if no CoT blocks in batch)
    """
    x0_hat = compute_x0_hat(z_t, v_pred, t)  # (L_total, d)

    # Reshape into blocks using txt_shape
    block_sizes = txt_shape.squeeze(-1)  # (B_total,)
    cumsum = torch.cat([torch.zeros(1, device=block_sizes.device, dtype=torch.long),
                        block_sizes.cumsum(dim=0)])

    total_loss = torch.tensor(0.0, device=v_pred.device)
    n_anchors = 0

    sample_start = 0  # block index within the batch
    for b_idx, (step_latents, n_cot) in enumerate(
        zip(step_latents_batch, n_cot_blocks_batch)
    ):
        if n_cot == 0:
            sample_start += len(step_latents) + 2  # +2 for answer blocks
            continue

        for cot_b in range(min(n_cot, len(step_latents))):
            block_idx = sample_start + cot_b
            lo = cumsum[block_idx].item()
            hi = cumsum[block_idx + 1].item()

            # Mean pool x0_hat over this block
            x0_block = x0_hat[lo:hi].mean(dim=0)  # (d,)

            # Mean pool time for this block
            t_block = t[lo:hi].mean()

            # Gaussian time weight
            w = torch.exp(-(t_block - 0.5)**2 / time_kernel_sigma**2)

            # Anchor target: mean-pooled step latent
            anchor = step_latents[cot_b].to(v_pred.device)

            total_loss = total_loss + w * F.mse_loss(x0_block, anchor)
            n_anchors += 1

        sample_start += len(step_latents) + 2

    if n_anchors == 0:
        return total_loss  # 0.0

    return total_loss / n_anchors
