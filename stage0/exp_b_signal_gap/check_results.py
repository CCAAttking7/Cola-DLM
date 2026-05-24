import json

with open("/root/autodl-tmp/cola-dlm/stage0/exp_b_signal_gap/results.json") as f:
    results = json.load(f)

for i, r in enumerate(results[:5]):
    print(f"=== Sample {i} (id={r['id']}) ===")
    print(f"Question: {r['question'][:150]}")
    print(f"Expected answer: {r['expected_answer']}")
    print(f"Generated ({len(r['generated'])} chars):")
    print(r['generated'][:400])
    print(f"Correct: {r['correct']}")
    print(f"Captured blocks: {list(r['captured'].keys())}")
    if r['captured']:
        bk0 = r['captured']['0']
        print(f"  Block 0 timesteps: {list(bk0.keys())}")
        x0_shape = bk0[list(bk0.keys())[0]]
        print(f"  x0_hat shape: {len(x0_shape)} x {len(x0_shape[0])}")
    print()
