"""E41 (2026-12-09): a built mix's mix.json with some phases' training sources replaced, for a cool-down probe that
changes the decay's data and nothing else. The patch is a JSON object {phase: {"train": [...]}, ...}; every source it
names must already be built in the mix (same shards, same tokenizer), and each phase's weights must sum to 1.
    python infra/aws/jobs/e41_mix_patch.py MIX_JSON PATCH_JSON OUT_JSON
"""
import json
import sys

mix = json.load(open(sys.argv[1]))
patch = json.load(open(sys.argv[2]))
for ph, new in patch.items():
    if ph.startswith("_"):
        continue
    assert ph in mix["phases"], f"no phase {ph}"
    names = {s["name"] for s in new["train"]}
    missing = names - set(mix["sources"])
    assert not missing, f"sources not in the mix: {missing}"
    total = sum(s["weight"] for s in new["train"])
    assert abs(total - 1.0) < 1e-6, f"{ph}: weights sum to {total}"
    mix["phases"][ph]["train"] = new["train"]
    print(f"{ph}: " + ", ".join(f"{s['name']} {s['weight']}" for s in new["train"]))
mix["name"] = mix.get("name", "") + "+" + patch.get("_name", "patch")
json.dump(mix, open(sys.argv[3], "w"), indent=1)
