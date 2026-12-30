"""English LAMBADA passage transfer. Run as a module from the repository root."""
from hashlib import sha256
import subprocess
import sys
import time
import numpy as np
from filelock import FileLock
import pyarrow.parquet as pq

from .tmlr_confirm import OUT, model_path, profile, score, study
from .tmlr_phase2 import prevent_idle_sleep

dest = OUT/"lambada"
families = ("smol","qwen","tiny","qwen3b")
digest = "99d8a9e54cda761c6340ddd4fa6feda7f846ffb0e716afa52968dea75495eea7"


def select_rows():
    file = dest/"en.parquet"
    if sha256(file.read_bytes()).hexdigest()!=digest:
        raise ValueError("LAMBADA file differs from the pinned English test release")
    texts = pq.read_table(file,columns=["text"])["text"].to_pylist()
    unique = {}
    for i,t in enumerate(texts):
        if len(t)>100:
            unique.setdefault(t,i)
    indices = np.random.default_rng(20261229).choice(list(unique.values()),500,replace=False)
    rows = [(int(i),sha256(texts[i].encode()).hexdigest(),texts[i]) for i in sorted(indices)]
    manifest = "".join(f"{i},{h}\n" for i,h,_ in rows)
    path = dest/"sample.csv"
    if not path.exists():
        with path.open("x") as f:
            f.write(manifest)
    assert path.read_text()==manifest and len({h for _,h,_ in rows})==500
    return rows


def summarize(rows):
    lines = ["P-S nats per scored target. Seed means 42 43 44, mean, seed SD, replaced fraction"]
    for family in families:
        for target in study.TARGETS:
            means,coverage = [],[]
            for seed in study.SEEDS:
                draws = []
                for draw in profile.DRAWS:
                    with np.load(dest/f"{family}-{seed}-{target}-{draw}.npz") as z:
                        np.testing.assert_array_equal(z["rows"],[i for i,_,_ in rows])
                        np.testing.assert_array_equal(z["articles"],[h for _,h,_ in rows])
                        n = z["tokens"].sum()
                        assert n>0 and len(z["positions"])>0
                        draws.append((z["profile_passage"]-z["same_id_passage"]).sum()/n)
                        coverage.append(len(z["positions"])/n)
                means.append(np.mean(draws))
            assert np.isfinite(means).all()
            lines.append(f"{family} {target} "+ " ".join(f"{v:.8f}" for v in
                         (*means,np.mean(means),np.std(means,ddof=1),np.mean(coverage))))
    tmp = dest/"results.partial"
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(dest/"results.txt")
    print(*lines,sep="\n")


def main():
    if sys.argv[1:] not in ([],["--check"]):
        raise SystemExit("Usage: python -m new.experiments.tmlr_lambada [--check]")
    with FileLock(dest/".lock",timeout=0):
        rows = select_rows()
        pin = study.read(OUT/"protocol.json")
        models = {f:model_path(f,pin) for f in families}
        jobs = []
        for family in families:
            for seed in study.SEEDS:
                for target in study.TARGETS:
                    folder = profile.ROOTS[family]/f"{family}-{seed}"/f"dlr{target}"
                    assert study.arm(folder)["type"]=="token_dlr"
                    if not all((dest/f"{family}-{seed}-{target}-{d}.npz").exists() for d in profile.DRAWS):
                        jobs.append((family,seed,target))
        print("500 passages, 24 checkpoints verified,",len(jobs),"pending",flush=True)
        if "--check" in sys.argv:
            return
        start = time.monotonic()
        with prevent_idle_sleep():
            for i,(family,seed,target) in enumerate(jobs,1):
                print(i,len(jobs),family,seed,target,flush=True)
                score("lambada",rows,family,seed,target,models[family],profile.ROOTS[family])
                print("Approx hours remaining",round((time.monotonic()-start)*(len(jobs)-i)/i/3600,2),flush=True)
        summarize(rows)
        subprocess.run([sys.executable,"-m","new.experiments.tmlr_predict"],check=True)


if __name__=="__main__":
    main()

