"""
Experiment B: Anchor Signal Gap Quantification

Measures whether intermediate x-predictions from Cola DLM's denoising
trajectory differ between correct and incorrect generations.

Phase 1: Run inference on GSM8K samples, capture:
  - Final answer correctness
  - x̂₀^(b,t) for first K=4 blocks at t_norm = 0.25, 0.5, 0.75

Phase 2: Compare MSE and cosine similarity between x̂₀ and CoT step VAE encodings,
         split by correctness group.

Usage:
  python stage0/exp_b_signal_gap/run_exp_b.py --n_samples 200
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
os.chdir(REPO)

from cola_dlm import ColaDiTModel, ColaTextVAEModel
from cola_dlm.inference import apply_prompt_template, _shape_tensor


# ═══════════════════════════════════════════════════════════
# GSM8K data loading
# ═══════════════════════════════════════════════════════════

def load_gsm8k_test(n_samples=200):
    """Load GSM8K test set with parsed CoT steps."""
    df = pd.read_parquet(REPO / "stage0/data/gsm8k_test.parquet")
    print(f"GSM8K test: {len(df)} samples, using {n_samples}")

    samples = []
    for i in range(min(n_samples, len(df))):
        row = df.iloc[i]
        question = row["question"]
        answer = row["answer"]

        parts = answer.split("####")
        reasoning = parts[0].strip()
        final_answer = parts[1].strip() if len(parts) > 1 else ""

        # Parse steps
        lines = [l.strip() for l in reasoning.split("\n") if l.strip()]
        steps = []
        for line in lines:
            formula_match = re.findall(r'<<(.+?)>>', line)
            formula = " ; ".join(formula_match) if formula_match else ""
            nl_text = re.sub(r'<<.+?>>', '', line).strip()
            if nl_text or formula:
                steps.append({"raw": line, "nl_text": nl_text, "formula": formula})

        if len(steps) >= 2:
            samples.append({
                "id": i, "question": question, "steps": steps,
                "final_answer": final_answer, "n_steps": len(steps),
            })

    print(f"  Parsed {len(samples)} samples with >= 2 steps")
    return samples


# ═══════════════════════════════════════════════════════════
# Inference with intermediate state capture
# ═══════════════════════════════════════════════════════════

def run_inference_with_capture(samples, dit, vae, tokenizer, device, args):
    """
    Run Cola DLM inference on GSM8K prompts, capturing:
    - x̂₀^(b,t) at target normalized timesteps for first K blocks
    - Final generated text
    """
    print(f"\nRunning inference on {len(samples)} samples...")

    T = 1000.0
    K = 4  # First K blocks to capture
    target_times = [0.75, 0.5, 0.25]  # Normalized
    timestep_num = args.timestep_num

    results = []
    batch_size = args.batch_size

    for batch_start in range(0, len(samples), batch_size):
        batch_samples = samples[batch_start:batch_start + batch_size]
        batch_results = process_batch(
            batch_samples, dit, vae, tokenizer, device,
            T, K, target_times, timestep_num, args
        )
        results.extend(batch_results)
        print(f"  Batch {batch_start//batch_size + 1}/"
              f"{(len(samples)+batch_size-1)//batch_size} "
              f"({batch_start + len(batch_samples)}/{len(samples)} samples)")

    return results


def process_batch(samples, dit, vae, tokenizer, device,
                  T, K, target_times, timestep_num, args):
    """Process one batch: encode → prior transport → decode, capturing intermediates."""
    batch_size = len(samples)
    scale = vae.scaling_factor
    shift = vae.shifting_factor
    patch_size = vae.patch_size
    block_size = dit.block_size
    chunk = patch_size * block_size
    latent_dim = vae.latent_dim

    # ── Step 1: Build prompts & tokenize ──
    batch_prompts_text = []
    input_ids_list = []
    token_labels_list = []

    gsm8k_prefix = (
        "Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
        "After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
        "Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. "
        "So there must have been 21 - 15 = 6 trees planted.\n#### 6\n\n"
        "Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n"
        "Answer: There are originally 3 cars. 2 more cars arrive. "
        "3 + 2 = 5 cars.\n#### 5\n\n"
    )
    for s in samples:
        prompt_str = gsm8k_prefix + f"Question: {s['question']}\nAnswer:"
        batch_prompts_text.append(prompt_str)
        ids = tokenizer.encode(prompt_str).ids
        p_pad_len = (chunk - len(ids) % chunk) % chunk
        t_labels = [1] * len(ids) + [3] * p_pad_len
        ids = ids + [args.pad_token_id] * p_pad_len
        input_ids_list.append(torch.tensor(ids, dtype=torch.long, device=device))
        token_labels_list.append(torch.tensor(t_labels, dtype=torch.long, device=device))

    # ── Step 2: VAE encode (prefix) ──
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            enc = vae.encode(input_ids_list)
            latents_list = [((lat - shift) * scale).float() for lat in enc.latents_list]

    # ── Step 3: Latent labels & first-block layout ──
    latent_labels_list = []
    for t_labels in token_labels_list:
        n_patches = t_labels.shape[0] // patch_size
        reshaped = t_labels.view(n_patches, patch_size)
        c1 = (reshaped == 1).any(dim=1)
        c2 = (reshaped == 2).any(dim=1)
        lat = torch.full((n_patches,), 3, dtype=torch.long, device=device)
        lat[c2] = 2
        lat[c1] = 1
        latent_labels_list.append(lat)

    prompt_latent_counts = [int((lat == 1).sum().item()) for lat in latent_labels_list]

    prefix_list, first_block_latents_list = [], []
    first_block_labels_list = []
    first_block_prompt_token_counts = torch.zeros(batch_size, dtype=torch.long, device=device)

    for i in range(batch_size):
        num_ones = prompt_latent_counts[i]
        lat_total_i = latents_list[i].shape[0]
        pad_placeholder = latents_list[i][lat_total_i - block_size:lat_total_i].clone()

        if num_ones % block_size != 0:
            start_idx = (num_ones // block_size) * block_size
            if start_idx + block_size <= lat_total_i:
                block_latents = latents_list[i][start_idx:start_idx + block_size].clone()
                block_labels = latent_labels_list[i][start_idx:start_idx + block_size].clone()
                block_labels[block_labels == 3] = 2
                token_start = start_idx * patch_size
                token_labels_list[i]
                first_block_prompt_token_counts[i] = (
                    token_labels_list[i][token_start:token_start + block_size * patch_size] == 1
                ).sum()
                prefix_list.append(latents_list[i][:start_idx].clone())
                first_block_latents_list.append(block_latents)
                first_block_labels_list.append(block_labels)
            else:
                prefix_list.append(latents_list[i][:num_ones].clone())
                first_block_latents_list.append(pad_placeholder)
                first_block_labels_list.append(torch.full((block_size,), 2, dtype=torch.long, device=device))
        else:
            prefix_list.append(latents_list[i][:num_ones].clone())
            first_block_latents_list.append(pad_placeholder)
            first_block_labels_list.append(torch.full((block_size,), 2, dtype=torch.long, device=device))

    # ── Step 4: Set up KV cache & timesteps ──
    timesteps = torch.linspace(int(T), 0, timestep_num + 1, dtype=torch.float32)

    for block in dit.blocks:
        block.set_kv_cache(True)
    vae.set_kv_cache(True)

    # ── Prefix KV prefetch ──
    prefix_lens = [p.shape[0] for p in prefix_list]
    txt_shape_prefix = _shape_tensor(prefix_lens, device)

    has_prefix = any(p.shape[0] > 0 for p in prefix_list)
    if has_prefix:
        txt_prefix = torch.cat([p for p in prefix_list if p.shape[0] > 0], dim=0)
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _ = dit(
                    txt=txt_prefix.to(torch.bfloat16),
                    txt_shape=txt_shape_prefix,
                    txt_q_shape=txt_shape_prefix,
                    timestep=torch.zeros(txt_prefix.shape[0], device=device, dtype=torch.bfloat16),
                    update_kv=True,
                    use_kv_cache=True,
                )
                _ = vae.decode(
                    z=txt_prefix.to(torch.bfloat16),
                    txt_shape=txt_shape_prefix,
                    txt_q_shape=txt_shape_prefix,
                    update_kv=True,
                )

    # ── Step 5: Block-wise prior transport with intermediate capture ──
    max_new_tokens = args.max_new_tokens
    context_ids = None
    eos_status = torch.zeros(batch_size, dtype=torch.bool, device=device)
    max_blocks = (args.max_new_tokens + block_size * patch_size - 1) // (block_size * patch_size)

    # Store captured intermediates
    captured = [defaultdict(dict) for _ in range(batch_size)]  # captured[b][block_idx][t_norm] = x0_hat

    step = 0
    stop_flag = False

    # Build timestep index map for target times
    target_timestep_indices = {}
    for t_target in target_times:
        t_abs = t_target * T
        # Find closest timestep index
        diffs = torch.abs(timesteps - t_abs)
        target_timestep_indices[t_target] = torch.argmin(diffs).item()

    while not stop_flag:
        # Prepare current block's latents
        if step == 0:
            txt_shape_cum, current_block_latents = [], []
            for i in range(batch_size):
                prefix_len = prefix_lens[i]
                cur = torch.cat([prefix_list[i], first_block_latents_list[i]], dim=0) if prefix_len > 0 else first_block_latents_list[i]
                current_block_latents.append(cur)
                txt_shape_cum.append(cur.shape[0])
        else:
            txt_shape_cum = [prefix_lens[i] + (step + 1) * block_size for i in range(batch_size)]
            current_block_latents = [torch.randn(block_size, latent_dim, device=device) for _ in range(batch_size)]

        txt_shape_cum_t = _shape_tensor(txt_shape_cum, device)
        txt_q_shape = _shape_tensor([block_size] * batch_size, device)

        # Initialize noise
        noise_parts = []
        for i in range(batch_size):
            noise_parts.append(torch.randn(block_size, latent_dim, device=device))
        txt = torch.cat(noise_parts, dim=0)  # (B*block_size, latent_dim)

        # Euler integration with capture
        for t_idx, (t_curr, t_next) in enumerate(zip(timesteps[:-1], timesteps[1:])):
            t_norm = float(t_curr) / T
            ts_batch = torch.full((txt.shape[0],), t_curr, device=device)
            dt = (float(t_curr) - float(t_next)) / T

            txt_bf16 = txt.to(torch.bfloat16)
            ts_bf16 = ts_batch.to(torch.bfloat16)

            with torch.no_grad():
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    drift_cond = dit(
                        txt=txt_bf16, txt_shape=txt_shape_cum_t,
                        txt_q_shape=txt_q_shape, timestep=ts_bf16,
                        update_kv=False, use_kv_cache=True,
                    ).txt_sample

                    drift_uncond = dit(
                        txt=txt_bf16, txt_shape=txt_q_shape,
                        txt_q_shape=txt_q_shape, timestep=ts_bf16,
                        update_kv=False, use_kv_cache=False,
                    ).txt_sample

            drift = args.guidance_scale * (drift_cond - drift_uncond) + drift_uncond
            txt_next = txt - drift * dt
            txt = txt_next

            # Capture x̂₀ at target times
            for t_target in target_times:
                t_abs = t_target * T
                # Check if this is the closest step to target
                if t_idx == target_timestep_indices[t_target]:
                    # x̂₀ = z_t - t_norm * drift  (for linear FM path)
                    x0_hat = txt_bf16.float() - t_norm * drift.float()
                    for b in range(batch_size):
                        captured[b][step][t_target] = x0_hat[b * block_size:(b + 1) * block_size].cpu()

        # Decode current block
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                decoded = vae.decode(
                    z=txt.to(torch.bfloat16), txt_shape=txt_shape_cum_t,
                    txt_q_shape=txt_q_shape, update_kv=True,
                )
        decoded_logits = decoded.view(batch_size, block_size * patch_size, -1)

        # Sample tokens (greedy)
        log_probs = F.log_softmax(decoded_logits, dim=-1)
        one_block_ids = log_probs.argmax(dim=-1)

        if context_ids is None:
            context_ids = one_block_ids
        else:
            context_ids = torch.cat([context_ids, one_block_ids], dim=1)

        for b in range(batch_size):
            if args.eos_token_id is not None and args.eos_token_id in one_block_ids[b]:
                eos_status[b] = True
            if args.im_end_token_id is not None and args.im_end_token_id in one_block_ids[b]:
                eos_status[b] = True

        if eos_status.all():
            stop_flag = True

        # Commit to DiT KV cache
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _ = dit(
                    txt=txt.to(torch.bfloat16), txt_shape=txt_shape_cum_t,
                    txt_q_shape=txt_q_shape,
                    timestep=torch.zeros(txt.shape[0], device=device, dtype=torch.bfloat16),
                    update_kv=True, use_kv_cache=True,
                )

        step += 1
        if step * block_size * patch_size >= max_new_tokens:
            stop_flag = True

    # ── Step 6: Decode generated tokens ──
    context_ids_cpu = context_ids.detach().cpu()
    prompt_trim_counts = first_block_prompt_token_counts.detach().cpu().tolist()
    generated_texts = []
    for i, trim_count in enumerate(prompt_trim_counts):
        trim_count = max(0, min(int(trim_count), context_ids_cpu.shape[1]))
        trimmed = context_ids_cpu[i, trim_count:].tolist()
        generated_texts.append(tokenizer.decode(trimmed, skip_special_tokens=False))

    # ── Step 7: Check correctness ──
    batch_results = []
    for i, s in enumerate(samples):
        gen_text = generated_texts[i]
        # Extract final answer from generated text (look for #### or final number)
        correct = check_correctness(gen_text, s["final_answer"])

        batch_results.append({
            "id": s["id"],
            "question": s["question"],
            "generated": gen_text,
            "expected_answer": s["final_answer"],
            "correct": correct,
            "captured": {str(k): {str(t): v.numpy().tolist()
                                   for t, v in captured[i][k].items()}
                         for k in captured[i]},
            "n_steps": s["n_steps"],
            "steps": s["steps"],
        })

    # Clean KV cache for next batch
    for block in dit.blocks:
        block.set_kv_cache(False)
    vae.set_kv_cache(False)

    return batch_results


def check_correctness(gen_text, expected_answer):
    """Simple answer extraction and comparison."""
    # Extract number after ####
    m = re.search(r'####\s*(-?[\d.,]+)', gen_text)
    if m:
        gen_ans = m.group(1).replace(',', '').strip()
        exp_ans = expected_answer.replace(',', '').strip()
        try:
            return abs(float(gen_ans) - float(exp_ans)) < 1e-6
        except ValueError:
            return gen_ans == exp_ans
    # Fallback: extract last number
    nums = re.findall(r'-?[\d.,]+', gen_text)
    if nums:
        gen_ans = nums[-1].replace(',', '').strip()
        exp_ans = expected_answer.replace(',', '').strip()
        try:
            return abs(float(gen_ans) - float(exp_ans)) < 1e-6
        except ValueError:
            pass
    return False


# ═══════════════════════════════════════════════════════════
# Analysis
# ═══════════════════════════════════════════════════════════

def analyze(results, vae, tokenizer, device):
    """Compute MSE and cosine similarity between x̂₀ and CoT step VAE encodings."""
    print(f"\n{'='*60}")
    print("ANALYSIS: Anchor Signal Gap")
    print(f"{'='*60}")

    # Encode CoT steps with VAE
    print("Encoding CoT steps with VAE...")
    step_encodings = {}  # (sample_id, step_idx) -> mean pooled latent
    for r in results:
        for si, step in enumerate(r["steps"][:4]):  # First 4 steps
            if step["nl_text"]:
                ids = tokenizer.encode(step["nl_text"]).ids
                t = torch.tensor(ids, dtype=torch.long, device=device)
                with torch.no_grad():
                    enc = vae.encode([t])
                    step_encodings[(r["id"], si)] = enc.latents_list[0].mean(dim=0).cpu()

    # Compute metrics
    correct_data = defaultdict(list)  # {metric: [values]}
    incorrect_data = defaultdict(list)

    for r in results:
        target_dict = correct_data if r["correct"] else incorrect_data
        for block_str, time_dict in r["captured"].items():
            block_idx = int(block_str)
            if block_idx >= 4:
                continue
            for t_str, x0_hat_list in time_dict.items():
                t_norm = float(t_str)
                x0_hat = torch.tensor(x0_hat_list)  # (block_size, latent_dim)
                x0_hat_pooled = x0_hat.mean(dim=0)  # (latent_dim,)

                # Get corresponding step encoding
                step_key = (r["id"], block_idx)
                if step_key not in step_encodings:
                    continue
                anchor = step_encodings[step_key]  # (latent_dim,)

                # MSE
                mse = float(((x0_hat_pooled - anchor) ** 2).mean())
                target_dict[f"mse_b{block_idx}_t{t_norm:.2f}"].append(mse)

                # Cosine similarity
                cos = float(F.cosine_similarity(
                    x0_hat_pooled.unsqueeze(0), anchor.unsqueeze(0)))
                target_dict[f"cos_b{block_idx}_t{t_norm:.2f}"].append(cos)

    # Statistical tests
    n_correct = sum(1 for r in results if r["correct"])
    n_incorrect = len(results) - n_correct
    print(f"\nCorrect: {n_correct}, Incorrect: {n_incorrect}")
    print(f"Accuracy: {n_correct/len(results)*100:.1f}%")

    print(f"\n{'Metric':<30} {'Correct':<14} {'Incorrect':<14} {'p-value':<10} {'Sig?'}")
    print("-" * 70)

    significant_count = 0
    total_metrics = 0

    for metric in sorted(correct_data.keys()):
        c_vals = correct_data[metric]
        i_vals = incorrect_data[metric]
        if len(c_vals) < 5 or len(i_vals) < 5:
            continue

        c_mean = np.mean(c_vals)
        i_mean = np.mean(i_vals)
        t_stat, p_val = stats.ttest_ind(c_vals, i_vals, equal_var=False)
        sig = "✅" if p_val < 0.01 else ("⚠️" if p_val < 0.05 else "—")
        if p_val < 0.01:
            significant_count += 1
        total_metrics += 1

        print(f"{metric:<30} {c_mean:<14.4f} {i_mean:<14.4f} {p_val:<10.4f} {sig}")

    print(f"\n  Significant metrics: {significant_count}/{total_metrics}")

    # Decision
    mse_sig = any(
        stats.ttest_ind(correct_data.get(f"mse_b{b}_t{t:.2f}", [0]),
                        incorrect_data.get(f"mse_b{b}_t{t:.2f}", [0]),
                        equal_var=False).pvalue < 0.01
        for b in range(4) for t in [0.25, 0.5, 0.75]
        if len(correct_data.get(f"mse_b{b}_t{t:.2f}", [])) >= 5
        and len(incorrect_data.get(f"mse_b{b}_t{t:.2f}", [])) >= 5
    )
    cos_sig = any(
        stats.ttest_ind(correct_data.get(f"cos_b{b}_t{t:.2f}", [0]),
                        incorrect_data.get(f"cos_b{b}_t{t:.2f}", [0]),
                        equal_var=False).pvalue < 0.01
        for b in range(4) for t in [0.25, 0.5, 0.75]
        if len(correct_data.get(f"cos_b{b}_t{t:.2f}", [])) >= 5
        and len(incorrect_data.get(f"cos_b{b}_t{t:.2f}", [])) >= 5
    )

    print(f"\n  MSE  any significant: {mse_sig}")
    print(f"  Cosine any significant: {cos_sig}")
    print(f"\n  Decision:")
    if mse_sig and cos_sig:
        print(f"  → Both signals significant → use MSE anchor (simpler)")
    elif cos_sig and not mse_sig:
        print(f"  → Only cosine significant → use cosine similarity anchor")
    elif mse_sig and not cos_sig:
        print(f"  → Only MSE significant → use MSE anchor")
    else:
        print(f"  → Neither significant → go to Experiment C fallback")

    return correct_data, incorrect_data


# ═══════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_samples", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--guidance_scale", type=float, default=7.0)
    parser.add_argument("--timestep_num", type=int, default=16)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--pad_token_id", type=int, default=100277)
    parser.add_argument("--eos_token_id", type=int, default=100257)
    parser.add_argument("--im_end_token_id", type=int, default=100265)
    parser.add_argument("--output", type=str,
                        default="stage0/exp_b_signal_gap/results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load models
    print("Loading DiT...")
    dit = ColaDiTModel.from_pretrained(
        str(REPO / "hf_models/cola_dlm/cola_dit")).to(device)
    dit.eval()
    print("Loading VAE...")
    vae = ColaTextVAEModel.from_pretrained(
        str(REPO / "hf_models/cola_dlm/cola_vae")).to(device)
    vae.eval()
    tokenizer = Tokenizer.from_file(str(REPO / "hf_models/tokenizer.json"))

    # Load data
    samples = load_gsm8k_test(args.n_samples)

    # Run inference with capture
    results = run_inference_with_capture(
        samples, dit, vae, tokenizer, device, args)

    # Save results
    output_path = REPO / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved {len(results)} results to {output_path}")

    # Analyze
    correct_data, incorrect_data = analyze(results, vae, tokenizer, device)

    # Save analysis
    analysis = {
        "correct_data": {k: v for k, v in correct_data.items()},
        "incorrect_data": {k: v for k, v in incorrect_data.items()},
    }
    analysis_path = REPO / "stage0/exp_b_signal_gap/analysis.json"
    with open(analysis_path, "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"Saved analysis to {analysis_path}")


if __name__ == "__main__":
    main()
