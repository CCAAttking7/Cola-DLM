"""
GSM8K data loading and VAE pre-encoding for RAFM training.

Each sample produces: (question, [step_1, ..., step_K], final_answer)
VAE encodes each component to latent z_0 sequences.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from tokenizers import Tokenizer


def parse_gsm8k_answer(answer: str) -> tuple[list[str], str]:
    """Parse GSM8K answer into reasoning steps and final answer.

    Returns (steps: list of step text, final_answer: str).
    """
    import re
    parts = answer.split("####")
    reasoning = parts[0].strip()
    final_ans = parts[1].strip() if len(parts) > 1 else ""

    lines = [l.strip() for l in reasoning.split("\n") if l.strip()]
    steps = []
    for line in lines:
        # Remove formula markers <<...>> for clean text
        clean = re.sub(r'<<.+?>>', '', line).strip()
        if clean:
            steps.append(clean)

    return steps, final_ans


class GSM8KLatentDataset(torch.utils.data.Dataset):
    """GSM8K dataset with VAE-pre-encoded latents.

    Each item:
        - z_0: (L, latent_dim) — full latent sequence of CoT + answer
        - txt_shape: (B, 1) — NA layout block lengths
        - step_latents: list of (latent_dim,) — step mean-pooled encodings
        - n_cot_blocks: int — number of blocks corresponding to CoT steps
    """

    def __init__(
        self,
        data_path: str,
        vae,
        tokenizer: Tokenizer,
        device: torch.device,
        block_size: int = 64,
        n_samples: Optional[int] = None,
        max_cot_steps: int = 6,
        min_cot_steps: int = 2,
        answer_blocks: int = 2,
        cache_path: Optional[str] = None,
    ):
        self.vae = vae
        self.tokenizer = tokenizer
        self.device = device
        self.block_size = block_size
        self.max_cot_steps = max_cot_steps
        self.min_cot_steps = min_cot_steps
        self.answer_blocks = answer_blocks
        self.scale = vae.scaling_factor
        self.shift = vae.shifting_factor

        # Load data
        df = pd.read_parquet(data_path)
        if n_samples is not None:
            df = df.head(n_samples)

        # Parse and filter samples
        self.samples = []
        for _, row in df.iterrows():
            steps, final_ans = parse_gsm8k_answer(row["answer"])
            if self.min_cot_steps <= len(steps) <= self.max_cot_steps:
                self.samples.append({
                    "question": row["question"],
                    "steps": steps,
                    "final_answer": final_ans,
                })

        print(f"GSM8KLatentDataset: {len(self.samples)} samples "
              f"(filtered to {min_cot_steps}-{max_cot_steps} steps)")

        # Pre-encode if cache_path provided
        self._cache = None
        if cache_path:
            cache_file = Path(cache_path)
            if cache_file.exists():
                self._cache = torch.load(cache_file, weights_only=False)
                print(f"Loaded cached latents from {cache_path}")
            else:
                self._pre_encode()
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                torch.save(self._cache, cache_file)
                print(f"Saved cached latents to {cache_path}")
        else:
            self._pre_encode()

    def _pre_encode(self):
        """Encode all samples with VAE (moved to device temporarily)."""
        self._cache = []
        scale, shift = self.scale, self.shift

        vae_device = next(self.vae.parameters()).device
        self.vae.to(self.device)

        for idx, sample in enumerate(self.samples):
            with torch.no_grad():
                # Encode full CoT + answer text
                full_text = " ".join(sample["steps"] + [sample["final_answer"]])
                ids = self.tokenizer.encode(full_text).ids
                t = torch.tensor(ids, dtype=torch.long, device=self.device)
                enc = self.vae.encode([t])
                z_0 = ((enc.latents_list[0] - shift) * scale).float().cpu()

                # Encode each step separately for anchor targets
                step_latents = []
                for step_text in sample["steps"]:
                    step_ids = self.tokenizer.encode(step_text).ids
                    st = torch.tensor(step_ids, dtype=torch.long, device=self.device)
                    step_enc = self.vae.encode([st])
                    step_latent = ((step_enc.latents_list[0] - shift) * scale).float()
                    step_latents.append(step_latent.mean(dim=0).cpu())

            self._cache.append({
                "z_0": z_0,
                "step_latents": step_latents,
                "n_steps": len(sample["steps"]),
            })

            if (idx + 1) % 100 == 0:
                print(f"  Pre-encoded {idx + 1}/{len(self.samples)} samples")

        self.vae.to(vae_device)  # back to original device to free GPU memory

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self._cache[idx]
        z_0 = item["z_0"]  # (L, latent_dim)
        n_steps = item["n_steps"]
        step_latents = item["step_latents"]

        # Pad/truncate to block-aligned length
        L = z_0.shape[0]
        latent_dim = z_0.shape[1]
        total_blocks = n_steps + self.answer_blocks
        target_len = total_blocks * self.block_size

        if L < target_len:
            pad = torch.zeros(target_len - L, latent_dim)
            z_0 = torch.cat([z_0, pad], dim=0)
        elif L > target_len:
            z_0 = z_0[:target_len]

        # Build txt_shape: (total_blocks, 1)
        txt_shape = torch.full((total_blocks, 1), self.block_size, dtype=torch.long)

        return {
            "z_0": z_0,                    # (total_blocks * block_size, latent_dim)
            "txt_shape": txt_shape,         # (total_blocks, 1)
            "step_latents": step_latents,   # list of (latent_dim,) tensors
            "n_cot_blocks": n_steps,        # scalar
        }


def collate_rafm_batch(batch: list[dict]) -> dict:
    """Collate variable-length samples into NA / flatten-concat form."""
    # Concatenate z_0 along sequence axis (NA form)
    z_0_list = [item["z_0"] for item in batch]
    z_0_cat = torch.cat(z_0_list, dim=0)  # (L_total, latent_dim)

    # txt_shape: per-sample block lengths
    txt_shape_list = [item["txt_shape"] for item in batch]
    txt_shape_cat = torch.cat(txt_shape_list, dim=0)  # (B_total, 1)

    # step_latents: variable-length list
    step_latents_batch = [item["step_latents"] for item in batch]
    n_cot_blocks_batch = [item["n_cot_blocks"] for item in batch]

    return {
        "z_0": z_0_cat,
        "txt_shape": txt_shape_cat,
        "step_latents": step_latents_batch,
        "n_cot_blocks": n_cot_blocks_batch,
    }
