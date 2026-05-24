"""Quick test: can Cola DLM generate reasonable GSM8K answers?"""
import sys, os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
os.chdir(REPO)

import torch
import pandas as pd
from tokenizers import Tokenizer
from cola_dlm import ColaDiTModel, ColaTextVAEModel, generate_task_repaint_inference

device = torch.device("cuda")
print("Loading models...")
dit = ColaDiTModel.from_pretrained(str(REPO / "hf_models/cola_dlm/cola_dit")).to(device)
dit.eval()
vae = ColaTextVAEModel.from_pretrained(str(REPO / "hf_models/cola_dlm/cola_vae")).to(device)
vae.eval()
tokenizer = Tokenizer.from_file(str(REPO / "hf_models/tokenizer.json"))

# Load GSM8K test
df = pd.read_parquet(REPO / "stage0/data/gsm8k_test.parquet")

# Few-shot prompt
few_shot = (
    "Question: There are 15 trees in the grove. Grove workers will plant trees today. "
    "After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
    "Answer: There are 15 trees originally. Then 21 trees after planting. "
    "21 - 15 = 6 trees were planted.\n#### 6\n\n"
    "Question: If there are 3 cars and 2 more arrive, how many cars are there?\n"
    "Answer: 3 + 2 = 5 cars.\n#### 5\n\n"
)

# Test with a few prompts
for i in range(5):
    row = df.iloc[i]
    full_prompt = few_shot + f"Question: {row['question']}\nAnswer:"

    print(f"\n{'='*60}")
    print(f"Sample {i}")
    print(f"Q: {row['question'][:120]}")
    print(f"Expected answer: {row['answer'].split('####')[-1].strip()}")

    prompts = [{"question": full_prompt}]
    results = generate_task_repaint_inference(
        dit=dit, vae=vae, tokenizer=tokenizer,
        prompts=prompts, task_name="lambada",
        device=device, max_new_tokens=256,
        temperature=0.0, guidance_scale=7.0,
        timestep_num=16, pad_token_id=100277,
    )
    gen = results[0]["generate"]
    print(f"Generated ({len(gen)} chars):")
    print(gen[:400])
