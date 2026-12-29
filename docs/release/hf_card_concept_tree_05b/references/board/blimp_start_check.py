"""Does SmolLM3-3B-Base's low BLiMP come from the token put before each sentence?

Scores 200 pairs of three BLiMP sets that SmolLM3 fails (the pairs differ in their first word) with three starts:
the end-of-text token (what lm-eval puts first when a tokenizer has no start token), <|begin_of_text|>, and none
(the first word unscored). bf16 and fp32. SmolLM2-360M, same code, as the control.

    python blimp_start_check.py out.json
"""
import json
import sys

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

SETS = ["only_npi_licensor_present", "wh_vs_that_with_gap", "superlative_quantifiers_2"]


def score(model, pre, ids):
    x = torch.tensor([pre + ids], device="cuda")
    with torch.no_grad():
        lp = torch.log_softmax(model(x).logits.float(), -1)
    start = len(pre) if pre else 1
    return lp[0, start - 1:-1].gather(-1, x[0, start:, None]).sum().item()


def run(name, dtypes, starts, res):
    tok = AutoTokenizer.from_pretrained(name)
    for dt in dtypes:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dt)).cuda().eval()
        for sub in SETS:
            ds = load_dataset("nyu-mll/blimp", sub, split="train").select(range(200))
            for sname, pre in starts(tok).items():
                ok = 0
                for ex in ds:
                    g = score(model, pre, tok(ex["sentence_good"], add_special_tokens=False)["input_ids"])
                    b = score(model, pre, tok(ex["sentence_bad"], add_special_tokens=False)["input_ids"])
                    ok += g > b
                k = f"{name.split('/')[-1]}/{dt}/{sub}/{sname}"
                res[k] = ok / len(ds)
                print(k, res[k], flush=True)
        del model
        torch.cuda.empty_cache()


res = {}
run("HuggingFaceTB/SmolLM3-3B-Base", ["bfloat16", "float32"],
    lambda t: {"end_of_text": [t.eos_token_id], "begin_of_text": [t.convert_tokens_to_ids("<|begin_of_text|>")],
               "none": []}, res)
run("HuggingFaceTB/SmolLM2-360M", ["bfloat16"],
    lambda t: {"its_start": [t.bos_token_id if t.bos_token_id is not None else t.eos_token_id], "none": []}, res)
json.dump(res, open(sys.argv[1], "w"), indent=1)
