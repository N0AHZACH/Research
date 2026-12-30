"""Recover one frozen calibration row using math SDPA for the forward check."""

import argparse
from pathlib import Path

import torch
from filelock import FileLock
from torch.nn.attention import SDPBackend, sdpa_kernel

from . import tmlr_study as study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--family", required=True, choices=study.MODELS)
    parser.add_argument("--seed", required=True, type=int, choices=study.SEEDS)
    parser.add_argument("--budget", required=True, type=int, choices=study.TARGETS)
    args = parser.parse_args()
    root = args.out.resolve()
    with FileLock(root / ".lock", timeout=0):
        frozen = study.read(root / "protocol.json")
        if (study.git("status", "--porcelain", "--untracked-files=no")
                or study.git("rev-parse", "HEAD") != frozen["commit"]):
            raise ValueError("Calibration requires a clean checkout of the frozen revision")
        folder = root / f"{args.family}-{args.seed}"
        output = folder / f"cal{args.budget}.json"
        if output.exists():
            print("Calibration already exists:", output)
            return
        checkpoint = folder / f"dlr{args.budget}"
        for name, digest in study.read(checkpoint / "hashes.json").items():
            if study.ev.file_sha256(checkpoint / name) != digest:
                raise ValueError(f"Checkpoint changed: {name}")
        model = study.load_study_model(frozen, args.family)
        spec = study.arm(checkpoint)
        cfg = dict(model_id=model, device="cuda", dtype="bfloat16",
                   attention_implementation="sdpa", merge_lora=False)
        loaded = study.ev.load_variant(cfg, spec)
        try:
            with sdpa_kernel(SDPBackend.MATH):
                study.check_forward(torch, loaded)
        finally:
            study.ev.cleanup_loaded(loaded)
        del loaded
        row = study.measure(spec, model, frozen, "validation")
        row["forward_check"] = {
            "sdpa_backend": "math", "measurement_sdpa_backend": "default",
            "runner_sha256": study.ev.file_sha256(Path(__file__)),
            "study_commit": frozen["commit"],
        }
        study.save(output, row)
        print(output, "perplexity", row["ppl"]["perplexity"],
              "achieved_skip", row["routing"]["achieved_skip"])


if __name__ == "__main__":
    main()
