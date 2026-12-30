"""Post hoc model extension with a pinned snapshot and isolated preflight."""
import argparse
from pathlib import Path

from filelock import FileLock
from huggingface_hub import snapshot_download
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from . import tmlr_study as study
from . import tmlr_same_token_pilot as donor
from .tmlr_review_backend import ROOT

MODELS = {"smol": "HuggingFaceTB/SmolLM2-1.7B", "qwen3b": "Qwen/Qwen2.5-3B"}


REVISIONS = {
    "smol": "effd688a12921b4cc83e3312b6feb579f70f9c71",
    "qwen3b": "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b",
}


def main(family, preflight_only, matched_only=False):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This local extension requires BF16 CUDA support")
    root = Path("new/artifacts") / f"tmlr-extension-{family}"
    root.mkdir(exist_ok=True)
    repo = MODELS[family]
    frozen = study.read(ROOT / "protocol.json")
    with FileLock(root / ".lock", timeout=0):
        pin = study.cache(root / "model.json", lambda: {
            "repo": repo, "revision": REVISIONS[family],
            "dataset_revision": frozen["dataset_revision"]})
        assert pin["repo"] == repo and pin["dataset_revision"] == frozen["dataset_revision"]
        if pin["revision"] != REVISIONS[family]:
            raise ValueError("Existing run uses a different model revision")
        model = snapshot_download(repo, revision=pin["revision"],
                                  allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt", "*.jinja"])
        if matched_only:
            with sdpa_kernel(SDPBackend.MATH):
                for seed in study.SEEDS:
                    for target in study.TARGETS:
                        path = root / f"matched-{family}-{seed}-{target}-{donor.SEED}.json"
                        if not path.exists():
                            donor.run(family, seed, target, root=root, out=root, model=model, matched=True)
            return
        frozen["models"] = {family: pin["revision"]}
        study.save(root / "protocol.json", frozen)
        test = root / "preflight"
        test.mkdir(exist_ok=True)
        checkpoint = study.fit(test, "dlr50", model, frozen, 42, "token_dlr_50", steps=2)
        validation = study.cache(test / "validation.json", lambda: study.measure(
            study.arm(checkpoint), model, frozen, "validation", check=True))
        import math
        ppl = validation["ppl"]["perplexity"]
        assert math.isfinite(ppl) and ppl > 0 and len(validation["ppl"]["examples"]) == 50
        print("Preflight passed", repo, "validation PPL", ppl, "training memory",
              study.read(checkpoint / "summary.json")["cuda_memory"],
              "evaluation memory", validation["cuda_memory"], flush=True)
        if preflight_only:
            return
        for seed in study.SEEDS:
            folder = root / f"{family}-{seed}"
            folder.mkdir(exist_ok=True)
            for target in study.TARGETS:
                path = study.fit(folder, f"dlr{target}", model, frozen, seed, f"token_dlr_{target}")
                spec = study.arm(path)
                with sdpa_kernel(SDPBackend.MATH):
                    native = study.cache(folder / f"native{target}.json",
                                         lambda: study.measure(spec, model, frozen, "test"))
                    for kind in study.SHUFFLES:
                        for draw in study.DRAWS:
                            result = study.cache(folder / f"{kind}{target}_{draw}.json",
                                lambda: study.measure(spec, model, frozen, "test", shuffle=(kind, draw)))
                            study.verify_shuffle(native, result)
                    tag = f"{family}-{seed}-{target}"
                    if not (root / f"same-token-pilot-{tag}.json").exists():
                        donor.run(family, seed, target, root=root, out=root, model=model)
                    for draw in (donor.SEED, donor.SEED+1, donor.SEED+2):
                        suffix = "" if draw == donor.SEED else f"-draw-{draw}"
                        if not (root / f"changed-position-{tag}{suffix}.json").exists():
                            donor.run(family, seed, target, True, draw, root=root, out=root, model=model)
                    print("Completed", tag, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=MODELS, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--matched-only", action="store_true",
                        help="Replay one equal-distance donor draw from existing fits")
    args = parser.parse_args()
    if args.matched_only and (args.family != "smol" or args.preflight_only):
        parser.error("--matched-only requires --family smol and existing fitted checkpoints")
    main(args.family, args.preflight_only, args.matched_only)
