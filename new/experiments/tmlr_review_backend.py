"""Replay the affected checkpoint on math SDPA and test batch-shape sensitivity."""
import os
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from . import tmlr_study as study
from . import evaluate as ev

ROOT = Path("new/artifacts/tmlr-fresh-20261123-170440")
OUT = Path("new/artifacts/tmlr-review")

def main():
    frozen = study.read(ROOT / "protocol.json")
    for family in ("qwen", "tiny"):
        model = study.load_study_model(frozen, family)
        cfg = dict(model_id=model, attention_implementation="sdpa", merge_lora=False)
        for seed in (43, 42, 44):
            for target in (50, 30):
                folder = ROOT / f"{family}-{seed}"
                spec = study.arm(folder / f"dlr{target}")
                if (family, seed, target) == ("qwen", 43, 50):
                    for split, kind, draw in [("validation", None, None), ("test", None, None)] + [
                            ("test", k, d) for k in study.SHUFFLES for d in study.DRAWS]:
                        name = f"math-{split}-{kind or 'native'}-{draw}.json"
                        with sdpa_kernel(SDPBackend.MATH):
                            study.cache(OUT / name, lambda: study.measure(spec, model, frozen, split,
                                        (kind, draw) if kind else None))
                path = OUT / f"probe-{family}-{seed}-{target}.json"
                if path.exists():
                    continue
                loaded = ev.load_variant(cfg, spec)
                try:
                    ids = loaded.tokenizer("A quick check of the routing implementation.", return_tensors="pt").input_ids.cuda()
                    mask = torch.ones_like(ids)
                    pad = torch.nn.functional.pad(ids, (0,8), value=loaded.tokenizer.pad_token_id).repeat(2,1)
                    pm = torch.nn.functional.pad(mask, (0,8)).repeat(2,1)
                    result = {}
                    from contextlib import nullcontext
                    for backend in ("default", "math"):
                        with sdpa_kernel(SDPBackend.MATH) if backend == "math" else nullcontext():
                            native, a = ev.routed_forward(torch, loaded, ids, mask, labels=ids)
                            padded, b = ev.routed_forward(torch, loaded, pad, pm, labels=pad.masked_fill(pm==0,-100))
                        changed = b[:,:ids.shape[1]] != a
                        result[backend] = dict(flips=int(changed.sum()), gates=changed.numel(),
                            vectors=int(changed.any(-1).sum()), tokens=changed.shape[0]*changed.shape[1],
                            delta_nll=float(padded.loss-native.loss))
                    study.save(path, result)
                finally:
                    ev.cleanup_loaded(loaded)

if __name__ == "__main__":
    main()
