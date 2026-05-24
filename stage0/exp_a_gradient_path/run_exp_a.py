"""
Experiment A: Gradient Path Semantic Loss Measurement.

Tests whether Cola DLM's FM gradient direction is misaligned with the
semantic (CE) gradient direction, compared to an AR model baseline.

Hypothesis:
    cos_sim(grad_FM, grad_CE) in Cola DLM
    << cos_sim(grad_CE_batch1, grad_CE_batch2) in AR model

If true, this is direct evidence that FM training optimises a direction
orthogonal to semantic quality — a unique pathology of continuous dLLMs.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from cola_dlm import ColaDiTModel, ColaTextVAEModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def compute_cola_gradients(
    dit, vae, tokenizer, sample_texts, device, block_size=4
):
    """Compute FM and CE gradients at DiT OUTPUT (v_pred) for each sample.

    Both gradients are the derivative of their respective loss w.r.t. the
    velocity prediction v_pred ∈ R^(L×16). This is the right comparison
    point because both losses "see" the same latent space.

    Returns:
        fm_grads: list of flattened ∂L_FM/∂v_pred
        ce_grads: list of flattened ∂L_CE/∂v_pred (backpropped through VAE decoder)
    """
    scale = vae.scaling_factor
    shift = vae.shifting_factor
    patch_size = vae.patch_size

    fm_grads = []
    ce_grads = []

    for idx, text in enumerate(sample_texts):
        ids = tokenizer.encode(text).ids
        chunk = patch_size * block_size
        pad_len = (chunk - len(ids) % chunk) % chunk
        ids = ids + [100277] * pad_len
        t_ids = torch.tensor(ids, dtype=torch.long, device=device)

        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                enc = vae.encode([t_ids])
                z_0 = ((enc.latents_list[0] - shift) * scale).float()

        z_1 = torch.randn_like(z_0)
        t_vec = torch.rand(z_0.shape[0], device=device)
        z_t = (1 - t_vec.view(-1, 1)) * z_0 + t_vec.view(-1, 1) * z_1
        v_target = z_1 - z_0

        n = z_t.shape[0]
        txt_shape = torch.tensor([[n]], dtype=torch.long, device=device)

        # --- FM gradient at v_pred ---
        # Forward DiT (no grad on input), detach output then enable grad
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                v_pred_raw = dit(
                    txt=z_t, txt_shape=txt_shape, txt_q_shape=txt_shape,
                    timestep=t_vec, update_kv=False, use_kv_cache=False,
                ).txt_sample.float()

        v_pred_fm = v_pred_raw.detach().requires_grad_(True)
        loss_fm = F.mse_loss(v_pred_fm, v_target)
        loss_fm.backward()
        grad_fm = v_pred_fm.grad.detach().flatten().cpu().clone()
        fm_grads.append(grad_fm)

        # --- CE gradient at v_pred (through VAE decoder) ---
        v_pred_ce = v_pred_raw.detach().requires_grad_(True)

        # x̂₀ = z_t - t * v_pred — chain rule gives ∂/∂v_pred = -t * ∂/∂x̂₀
        x0_hat = z_t - t_vec.view(-1, 1) * v_pred_ce

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = vae.decode(
                z=x0_hat, txt_shape=txt_shape, txt_q_shape=txt_shape,
                update_kv=False,
            )

        n_tokens = min(logits.shape[1], t_ids.shape[0])
        loss_ce = F.cross_entropy(
            logits[0, :n_tokens, :].float(), t_ids[:n_tokens]
        )
        loss_ce.backward()
        grad_ce = v_pred_ce.grad.detach().flatten().cpu().clone()
        ce_grads.append(grad_ce)

        del v_pred_raw, v_pred_fm, v_pred_ce, x0_hat, logits
        torch.cuda.empty_cache()

        if (idx + 1) % 20 == 0:
            print(f"  Cola sample {idx + 1}/{len(sample_texts)}")

    return fm_grads, ce_grads


def compute_ar_gradients(model, tokenizer, sample_texts, device):
    """Compute CE gradients at final hidden state for AR model.

    Splits samples into two halves, computes CE gradient for each half.
    Returns two lists of flattened gradients for cross-batch comparison.
    """
    half = len(sample_texts) // 2
    batch1 = sample_texts[:half]
    batch2 = sample_texts[half : 2 * half]

    grads_batch1 = []
    grads_batch2 = []

    for batch_idx, batch in enumerate([batch1, batch2]):
        for idx, text in enumerate(batch):
            inputs = tokenizer(text, return_tensors="pt", truncation=True,
                              max_length=256, padding=False).to(device)

            if inputs.input_ids.shape[1] < 4:
                continue

            # Get embeddings (need grad on them)
            embed = model.get_input_embeddings()
            with torch.enable_grad():
                input_embeds = embed(inputs.input_ids).detach().requires_grad_(True)
                attention_mask = inputs.attention_mask

                outputs = model(inputs_embeds=input_embeds, attention_mask=attention_mask,
                              output_hidden_states=True)
                hidden_states = outputs.hidden_states[-1]  # last layer

                # Next-token prediction CE loss
                shift_logits = model.lm_head(hidden_states[:, :-1, :])
                shift_labels = inputs.input_ids[:, 1:]
                loss_ce = F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    shift_labels.reshape(-1)
                )
                loss_ce.backward()

            grad = input_embeds.grad.detach().flatten().cpu().clone()
            if batch_idx == 0:
                grads_batch1.append(grad)
            else:
                grads_batch2.append(grad)

            if (idx + 1) % 10 == 0:
                print(f"  AR batch {batch_idx + 1}, sample {idx + 1}/{len(batch)}")

            torch.cuda.empty_cache()

    return grads_batch1, grads_batch2


def cosine_sim(a, b):
    a, b = a.float(), b.float()
    return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dit_path", default="hf_models/cola_dlm/cola_dit")
    parser.add_argument("--vae_path", default="hf_models/cola_dlm/cola_vae")
    parser.add_argument("--tokenizer_path", default="hf_models/tokenizer.json")
    parser.add_argument("--data_path", default="stage0/data/gsm8k_samples.json")
    parser.add_argument("--ar_model", default="gpt2-medium")
    parser.add_argument("--n_samples", type=int, default=200)
    parser.add_argument("--output_path", default="stage0/exp_a_gradient_path/results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load GSM8K samples
    import json
    with open(args.data_path) as f:
        samples = json.load(f)
    samples = samples[:args.n_samples]
    sample_texts = []
    for s in samples:
        if "steps" in s:
            # steps is list[dict] with 'nl_text' field, or list[str]
            step_texts = []
            for step in s["steps"][:3]:
                if isinstance(step, dict):
                    step_texts.append(step.get("nl_text", step.get("raw", "")))
                else:
                    step_texts.append(str(step))
            text = " ".join(step_texts)
        elif "answer" in s:
            text = s["answer"].split("####")[0].strip()
        else:
            text = s.get("question", "")
        if len(text) > 10:
            sample_texts.append(text)
    print(f"Loaded {len(sample_texts)} samples for gradient analysis")

    # ================================================================
    # Part 1: Cola DLM gradients
    # ================================================================
    print("\n" + "=" * 60)
    print("Part 1: Cola DLM gradient analysis")
    print("=" * 60)

    print("Loading Cola DLM...")
    vae = ColaTextVAEModel.from_pretrained(args.vae_path).to(device)
    dit = ColaDiTModel.from_pretrained(args.dit_path).to(torch.bfloat16).to(device)
    tokenizer = Tokenizer.from_file(args.tokenizer_path)
    dit.train()  # enable grad tracking
    vae.eval()

    print(f"Computing FM/CE gradients on {len(sample_texts)} samples...")
    fm_grads, ce_grads = compute_cola_gradients(
        dit, vae, tokenizer, sample_texts, device,
        block_size=dit.block_size
    )

    # Compute pairwise cosine similarities
    cola_cos_sims = []
    for g_fm, g_ce in zip(fm_grads, ce_grads):
        cola_cos_sims.append(cosine_sim(g_fm, g_ce))

    cola_mean = float(np.mean(cola_cos_sims))
    cola_std = float(np.std(cola_cos_sims))
    print(f"\nCola DLM FM-vs-CE cosine similarity: {cola_mean:.4f} ± {cola_std:.4f}")

    # Free Cola DLM memory
    del dit, vae
    torch.cuda.empty_cache()

    # ================================================================
    # Part 2: AR model gradients
    # ================================================================
    print("\n" + "=" * 60)
    print("Part 2: AR model gradient baseline")
    print("=" * 60)

    print(f"Loading {args.ar_model}...")
    ar_model = AutoModelForCausalLM.from_pretrained(
        args.ar_model, torch_dtype=torch.bfloat16
    ).to(device)
    ar_tokenizer = AutoTokenizer.from_pretrained(args.ar_model)
    if ar_tokenizer.pad_token is None:
        ar_tokenizer.pad_token = ar_tokenizer.eos_token
    ar_model.train()

    print(f"Computing CE gradients on {len(sample_texts)} samples (split into 2 batches)...")
    ar_grads1, ar_grads2 = compute_ar_gradients(
        ar_model, ar_tokenizer, sample_texts, device
    )

    # Cross-batch cosine similarities (batch1 vs batch2)
    ar_cos_sims = []
    n_pairs = min(len(ar_grads1), len(ar_grads2))
    for i in range(n_pairs):
        ar_cos_sims.append(cosine_sim(ar_grads1[i], ar_grads2[i]))

    ar_mean = float(np.mean(ar_cos_sims))
    ar_std = float(np.std(ar_cos_sims))
    print(f"\nAR model CE-vs-CE cosine similarity: {ar_mean:.4f} ± {ar_std:.4f}")

    # ================================================================
    # Part 3: Statistical comparison
    # ================================================================
    print("\n" + "=" * 60)
    print("Part 3: Statistical Analysis")
    print("=" * 60)

    t_stat, p_value = stats.ttest_ind(cola_cos_sims, ar_cos_sims, equal_var=False)
    cohens_d = (ar_mean - cola_mean) / np.sqrt((np.var(cola_cos_sims) + np.var(ar_cos_sims)) / 2)

    print(f"  Cola DLM FM-vs-CE:  {cola_mean:.4f} ± {cola_std:.4f}  (n={len(cola_cos_sims)})")
    print(f"  AR model CE-vs-CE:   {ar_mean:.4f} ± {ar_std:.4f}  (n={len(ar_cos_sims)})")
    print(f"  Gap (AR - Cola):     {ar_mean - cola_mean:.4f}")
    print(f"  Welch t-test:        t={t_stat:.2f}, p={p_value:.6f}")
    print(f"  Cohen's d:           {cohens_d:.4f}")
    print(f"  Gradient path loss:  {'✅ SIGNIFICANT' if p_value < 0.01 and ar_mean > cola_mean else '❌ NOT significant'}")

    # Save results
    results = {
        "cola": {
            "mean": cola_mean,
            "std": cola_std,
            "n": len(cola_cos_sims),
            "values": cola_cos_sims,
        },
        "ar": {
            "model": args.ar_model,
            "mean": ar_mean,
            "std": ar_std,
            "n": len(ar_cos_sims),
            "values": ar_cos_sims,
        },
        "comparison": {
            "gap": ar_mean - cola_mean,
            "t_statistic": float(t_stat),
            "p_value": float(p_value),
            "cohens_d": float(cohens_d),
            "significant": bool(p_value < 0.01 and ar_mean > cola_mean),
        },
    }

    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output_path}")


if __name__ == "__main__":
    main()
