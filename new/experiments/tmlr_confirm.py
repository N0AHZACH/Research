"""Run the frozen replication first, then secondary comparisons."""
from pathlib import Path
from filelock import FileLock
from . import tmlr_review_profile as profile

donor = profile.donor
study = donor.study
OUT = profile.OUT.parent / "tmlr-confirm"
PLAN = Path(__file__).with_name("confirmation.md")


def model_path(family, pin):
    return profile.snapshot_download(profile.MODELS.get(family) or study.MODELS[family],
        revision=profile.REVISIONS.get(family) or pin["models"][family], local_files_only=True,
        allow_patterns=["*.safetensors","*.json","*.model","*.txt","*.jinja"])


def main():
    OUT.mkdir(exist_ok=True)
    with FileLock(OUT/".lock", timeout=0):
        pin = study.read(donor.ROOT/"protocol.json")
        rows = donor.corpus(pin, "full")
        old = {a for _,a,_ in rows[:500]}
        fresh = [r for r in rows if r[1] not in old]
        assert len(fresh)==1328 and len({r[1] for r in fresh})==44
        plan = dict(plan=PLAN.read_text(encoding="utf8"), rows=[i for i,_,_ in fresh],
                    revisions=profile.REVISIONS)
        if study.cache(OUT/"plan.json", lambda: plan) != plan:
            raise ValueError("Frozen plan changed")
        pin["seeds"] = [45,46,47]
        study.cache(OUT/"protocol.json", lambda: pin)
        for family in ("qwen","qwen3b","smol"):
            model = model_path(family,pin)
            for seed in range(45,47 if family=="smol" else 48):
                folder = OUT/f"{family}-{seed}"
                folder.mkdir(exist_ok=True)
                for target in study.TARGETS:
                    print("Fit",family,seed,target,flush=True)
                    fit = study.fit(folder,f"dlr{target}",model,pin,seed,f"token_dlr_{target}",
                                    extra=("--cuda-dtype","bfloat16"), resume=True)
                    assert study.read(fit/"manifest.json")["precision"]=="torch.bfloat16"
                    if family!="smol":
                        score("fresh",fresh,family,seed,target,model,OUT)
        from .tmlr_secondary import run
        run(rows,pin)


def score(name, rows, family, seed, target, model, root, evaluator=profile.evaluate):
    dest = OUT/name
    dest.mkdir(exist_ok=True)
    if all((dest/f"{family}-{seed}-{target}-{d}.npz").exists() for d in profile.DRAWS):
        return
    with donor.sdpa_kernel(donor.SDPBackend.MATH):
        donor.run(family,seed,target,root=root,out=dest,model=model,
                  batch_size=1 if family=="qwen3b" else 4,profile_evaluator=evaluator,
                  evaluation_rows=rows)


if __name__=="__main__":
    main()
