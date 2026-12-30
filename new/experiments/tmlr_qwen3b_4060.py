"""Regenerate the Qwen2.5-3B extension entirely from local RTX 4060 fits."""
from pathlib import Path

from filelock import FileLock
from huggingface_hub import snapshot_download
import torch

from . import tmlr_review_extension as extension
from . import tmlr_same_token_pilot as donor
from . import tmlr_study as study


def main():
    gpu = torch.cuda.get_device_name()
    if "RTX 4060" not in gpu:
        raise RuntimeError(f"Expected RTX 4060, found {gpu}")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 support required")
    family = "qwen3b"
    root = Path("new/artifacts/tmlr-qwen3b-4060-bf16")
    root.mkdir(exist_ok=True)
    frozen = study.read(donor.ROOT / "protocol.json")
    repo, revision = extension.MODELS[family], extension.REVISIONS[family]
    with FileLock(root / ".lock", timeout=0):
        model = snapshot_download(repo, revision=revision,
                                  allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt", "*.jinja"])
        study.save(root / "protocol.json", frozen)
        study.save(root / "model.json", dict(repo=repo, revision=revision,
                                             dataset_revision=frozen["dataset_revision"], gpu=gpu))
        donor.self_check()
        for seed in study.SEEDS:
            folder = root / f"{family}-{seed}"
            folder.mkdir(exist_ok=True)
            for target in study.TARGETS:
                name = f"dlr{target}"
                fit = study.fit(folder, name, model, frozen, seed, f"token_dlr_{target}",
                                extra=("--cuda-dtype", "bfloat16"))
                manifest = study.read(fit / "manifest.json")
                if manifest["precision"] != "torch.bfloat16":
                    raise ValueError(f"Expected a BF16 fit: {fit}")
                assert manifest["hardware"]["gpu_name"] == gpu
                assert manifest["config"]["batch_size"] == 4
                tag = f"{family}-{seed}-{target}"
                with donor.sdpa_kernel(donor.SDPBackend.MATH):
                    study.cache(folder / f"native{target}.json", lambda: study.measure(
                        study.arm(fit), model, frozen, "test", batch_size=1))
                    for draw in range(donor.SEED, donor.SEED + 3):
                        suffix = "" if draw == donor.SEED else f"-draw-{draw}"
                        for path, matched in ((f"changed-position-{tag}{suffix}.json", False),
                                              (f"matched-{tag}-{draw}.json", True)):
                            if not (root / path).exists():
                                print(f"Evaluating {path}", flush=True)
                                donor.run(family, seed, target, changed_only=True, draw=draw,
                                          root=root, out=root, model=model, matched=matched, batch_size=1,
                                          require_baseline=False)
                    if not (root / f"controls-{tag}.json").exists():
                        print(f"Evaluating controls for {tag}", flush=True)
                        donor.run(family, seed, target, root=root, out=root, model=model,
                                  extra=True, changed_only=True, batch_size=1)
                print(f"Complete: {tag}", flush=True)


if __name__ == "__main__":
    main()
