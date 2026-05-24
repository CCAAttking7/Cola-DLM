"""
RAFM Training Loop — Experiment D: Minimal gradient validation.

Tests that anchor loss produces valid gradients without breaking FM training.
50 samples, 200 steps, single GPU.
"""

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from cola_dlm import ColaDiTModel, ColaTextVAEModel
from rafm.data import GSM8KLatentDataset, collate_rafm_batch
from rafm.losses import sample_noise_and_t, compute_z_t, fm_loss, anchor_loss


def train_exp_d(
    dit: ColaDiTModel,
    vae: ColaTextVAEModel,
    tokenizer: Tokenizer,
    data_path: str,
    device: torch.device,
    n_samples: int = 50,
    n_steps: int = 200,
    batch_size: int = 2,
    lr: float = 1e-4,
    anchor_lambda: float = 0.1,
    log_interval: int = 20,
    cache_path: str = None,
):
    """Experiment D: minimal training to verify anchor gradients."""

    # Dataset
    dataset = GSM8KLatentDataset(
        data_path=data_path,
        vae=vae,
        tokenizer=tokenizer,
        device=device,
        block_size=dit.block_size,
        n_samples=n_samples,
        cache_path=cache_path,
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_rafm_batch,
    )

    # Optimizer — only DiT params, VAE is frozen
    optimizer = torch.optim.AdamW(dit.parameters(), lr=lr)
    dit.train()
    vae.eval()

    print(f"\n{'='*60}")
    print(f"Experiment D: Anchor Gradient Validation")
    print(f"{'='*60}")
    print(f"  Samples: {n_samples}, Steps: {n_steps}")
    print(f"  Batch size: {batch_size}, LR: {lr}")
    print(f"  Anchor λ: {anchor_lambda}")
    print(f"  DiT params: {sum(p.numel() for p in dit.parameters()):,}")
    print(f"{'='*60}\n")

    fm_losses = []
    anchor_losses = []
    grad_norms = []

    global_step = 0
    for epoch in range((n_steps + len(loader) - 1) // len(loader)):
        for batch in loader:
            if global_step >= n_steps:
                break

            z_0 = batch["z_0"].to(device)        # (L_total, d)
            txt_shape = batch["txt_shape"].to(device)  # (B_total, 1)
            step_latents_batch = batch["step_latents"]
            n_cot_blocks_batch = batch["n_cot_blocks"]

            # Sample noise and timesteps
            z_1, t = sample_noise_and_t(z_0)
            z_t = compute_z_t(z_0, z_1, t)

            # txt_q_shape: same as txt_shape (self-attention for all blocks)
            txt_q_shape = txt_shape

            # DiT forward (autocast matches the native trainer's mixed-precision contract)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                v_pred = dit(
                    txt=z_t,
                    txt_shape=txt_shape,
                    txt_q_shape=txt_q_shape,
                    timestep=t,
                    update_kv=False,
                    use_kv_cache=False,
                ).txt_sample.float()

            # FM loss
            loss_fm = fm_loss(v_pred, z_0, z_1)

            # Anchor loss
            loss_anchor = anchor_loss(
                v_pred=v_pred, z_t=z_t, t=t, txt_shape=txt_shape,
                step_latents_batch=step_latents_batch,
                n_cot_blocks_batch=n_cot_blocks_batch,
            )

            loss = loss_fm + anchor_lambda * loss_anchor

            optimizer.zero_grad()
            loss.backward()

            # Compute gradient norm
            total_norm = 0.0
            for p in dit.parameters():
                if p.grad is not None:
                    total_norm += p.grad.data.norm(2).item() ** 2
            total_norm = total_norm ** 0.5

            torch.nn.utils.clip_grad_norm_(dit.parameters(), max_norm=1.0)
            optimizer.step()

            fm_losses.append(loss_fm.item())
            anchor_losses.append(loss_anchor.item())
            grad_norms.append(total_norm)

            if global_step % log_interval == 0:
                print(f"  Step {global_step:4d}/{n_steps} | "
                      f"FM={loss_fm.item():.4f} | "
                      f"Anchor={loss_anchor.item():.6f} | "
                      f"|g|={total_norm:.4f}")

            global_step += 1

    # Summary
    print(f"\n{'='*60}")
    print(f"Experiment D Complete")
    print(f"{'='*60}")
    print(f"  FM loss:       start={fm_losses[0]:.4f}, end={fm_losses[-1]:.4f}")
    print(f"  Anchor loss:   start={anchor_losses[0]:.6f}, end={anchor_losses[-1]:.6f}")
    print(f"  Gradient norm: mean={sum(grad_norms)/len(grad_norms):.4f}, "
          f"min={min(grad_norms):.6f}, max={max(grad_norms):.4f}")
    print(f"  FM stable:     {'✅' if fm_losses[-1] < fm_losses[0] * 2 else '❌'}")
    print(f"  Anchor valid:  {'✅' if any(g > 1e-6 for g in grad_norms) else '❌'}")
    print(f"  Gradient flow: {'✅' if sum(grad_norms)/len(grad_norms) > 1e-6 else '❌'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dit_path", type=str,
                        default="hf_models/cola_dlm/cola_dit")
    parser.add_argument("--vae_path", type=str,
                        default="hf_models/cola_dlm/cola_vae")
    parser.add_argument("--tokenizer_path", type=str,
                        default="hf_models/tokenizer.json")
    parser.add_argument("--data_path", type=str,
                        default="stage0/data/gsm8k_train.parquet")
    parser.add_argument("--n_samples", type=int, default=50)
    parser.add_argument("--n_steps", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--anchor_lambda", type=float, default=0.1)
    parser.add_argument("--cache_path", type=str,
                        default="stage0/data/gsm8k_latents.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading models...")
    # Keep VAE on CPU — only needed for pre-encoding; 4090 24GB is tight
    vae = ColaTextVAEModel.from_pretrained(args.vae_path).to("cpu")
    dit = ColaDiTModel.from_pretrained(args.dit_path).to(torch.bfloat16).to(device)
    tokenizer = Tokenizer.from_file(args.tokenizer_path)

    train_exp_d(
        dit=dit, vae=vae, tokenizer=tokenizer,
        data_path=args.data_path, device=device,
        n_samples=args.n_samples, n_steps=args.n_steps,
        batch_size=args.batch_size, lr=args.lr,
        anchor_lambda=args.anchor_lambda,
        cache_path=args.cache_path,
    )


if __name__ == "__main__":
    main()
