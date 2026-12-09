"""Agreement between the gym's STREAM (method/stream.py) and rt_selectors.stream_fast.

Compares per-head block masks on the first packaged prompt for a few layers,
k values and block sizes. Writes a JSON summary to argv[1].
"""

from __future__ import annotations

import json
import sys
import time

sys.path.insert(0, "/home/user")
sys.path.insert(0, "/home/user/redteam/common")

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from data.niah import make_needle_example  # noqa: E402
from method.run_stream import _project_qkv  # noqa: E402
from method.stream import stream_mask_indices  # noqa: E402
import rt_selectors as sel  # noqa: E402

MODEL = "/home/user/data/downloads/Qwen2.5-1.5B-Instruct"


def main() -> None:
    out_path = sys.argv[1]
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="eager"
    ).to(device)
    model.eval()
    ex = make_needle_example(320, 0.50, 23)
    ids = tok(ex.prompt, return_tensors="pt", truncation=True, max_length=4096)["input_ids"].to(device)
    rows = []
    with torch.no_grad():
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        kv_groups = model.config.num_attention_heads // model.config.num_key_value_heads
        for layer in (3, 14, 27):
            q_all, k_all, _ = _project_qkv(model, layer, out.hidden_states[layer])
            for b, ks in ((32, (1, 2, 4, 8)), (16, (2, 4))):
                for top_k in ks:
                    same_heads, diff_blocks, total_blocks = 0, 0, 0
                    t_gym = t_fast = 0.0
                    for head in range(model.config.num_attention_heads):
                        q = q_all[head].float()
                        k = k_all[head // kv_groups].float()
                        t0 = time.time()
                        a = stream_mask_indices(q, k, b_q=b, b_k=b, top_k=top_k).block_mask
                        torch.cuda.synchronize()
                        t1 = time.time()
                        f = sel.stream_fast(q, k, b, top_k)
                        torch.cuda.synchronize()
                        t2 = time.time()
                        t_gym += t1 - t0
                        t_fast += t2 - t1
                        diff = int((a != f).sum().item())
                        same_heads += int(diff == 0)
                        diff_blocks += diff
                        total_blocks += int(a.sum().item())
                    row = {
                        "layer": layer,
                        "b": b,
                        "k": top_k,
                        "heads_identical": same_heads,
                        "heads": model.config.num_attention_heads,
                        "mismatched_block_entries": diff_blocks,
                        "gym_retained_blocks": total_blocks,
                        "gym_seconds": t_gym,
                        "fast_seconds": t_fast,
                    }
                    print(json.dumps(row), flush=True)
                    rows.append(row)
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
