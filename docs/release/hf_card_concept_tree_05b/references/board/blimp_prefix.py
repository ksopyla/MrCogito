"""BLiMP (all 67 sets) for one 🤗 model with a chosen start token before each sentence.

lm-eval puts the tokenizer's start token before a sentence, or its end-of-text token when the tokenizer has none
(SmolLM3-3B-Base: none, so <|end_of_text|>). This run uses the start token the model's generation_config names.
Same settings as the board tier: 0-shot, bf16, max length 2,048, batch auto.

    python blimp_prefix.py HuggingFaceTB/SmolLM3-3B-Base 128000 out.json
"""
import json
import sys

from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM

model, prefix, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
lm = HFLM(pretrained=model, max_length=2048, batch_size="auto", device="cuda", dtype="bfloat16",
          prefix_token_id=prefix)
r = simple_evaluate(model=lm, tasks=["blimp"], num_fewshot=0)
json.dump({"model": model, "prefix_token_id": prefix, "prefix": lm.tokenizer.convert_ids_to_tokens(prefix),
           "results": r["results"], "versions": r.get("versions")}, open(out, "w"), indent=1, default=str)
print(r["results"].get("blimp"))
