"""Frozen SmolLM2 follow-up. Run from repository root with -m."""
import hashlib
from contextlib import contextmanager
import json
import shutil
import sys
import time
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
from filelock import FileLock

from .tmlr_confirm import OUT, donor, model_path, profile, study
from .tmlr_review_routes import HF_HUB_CACHE, pq

DEST = OUT.parent/"tmlr-phase2-smol"
N = 500
SEED = 20261228


def prepare():
    pin = study.read(OUT/"protocol.json")
    path = Path(HF_HUB_CACHE)/"datasets--Rowan--hellaswag/snapshots/218ec52e09a7e7462a5400043bb9a69a41d06b76/data/validation-00000-of-00001.parquet"
    data = pq.read_table(path,columns=["ctx","source_id"]).to_pydict()
    eligible = [(i,g,t) for i,(g,t) in enumerate(zip(data["source_id"],data["ctx"])) if len(t)>100]
    old = eligible[:N]
    assert [t for _,_,t in old]==[t for _,_,t in donor.corpus(pin,"hellaswag")]
    used = {g for _,g,_ in old}
    texts = {t for _,_,t in old}
    rows = []
    for i,g,t in eligible[N:]:
        if g and g not in used and t not in texts:
            rows.append((i,g,t))
            used.add(g)
            texts.add(t)
            if len(rows)==N:
                break
    assert len(rows)==N and len({g for _,g,_ in rows})==N
    rows += donor.corpus(pin,"full")[:N]
    manifest = [[i,g,hashlib.sha256(t.encode()).hexdigest()] for i,g,t in rows]
    file = DEST/"rows.json"
    if not file.exists():
        with file.open("x") as f:
            json.dump(manifest,f)
    assert json.loads(file.read_text())==manifest
    model = model_path("smol",pin)
    for seed in study.SEEDS:
        for target in study.TARGETS:
            arm = study.arm(profile.ROOTS["smol"]/f"smol-{seed}"/f"dlr{target}")
            assert arm["type"]=="token_dlr"
    return rows,model


def select(ids,valid,bank,target,gate):
    # Within a passage, prefer the prespecified stratum before looking at outcomes.
    rng = np.random.default_rng(SEED)
    early = np.array_split(np.arange(bank.shape[-1]),3)[0]
    regions = [a[0] for a in np.array_split(np.arange(bank.shape[-1]),3)]
    freq = np.bincount(ids[valid])
    corpus = np.arange(len(ids))//N
    choices = []
    for r in range(len(ids)):
        positions = rng.permutation(np.flatnonzero(valid[r]))
        for p in sorted(positions,key=lambda p: (ids[r,p]!=260) if target==30 else (ids[r,p]==260)):
            token = ids[r,p]
            if freq[token]<10:
                continue
            pool = valid[:,p]
            local = corpus==corpus[r]
            same = np.flatnonzero(pool & local & (ids[:,p]==token) & (bank[:,p]!=bank[r,p]).any(1))
            if not len(same):
                continue
            ref = rng.choice(same)
            flips = bank[:,p]!=bank[r,p]
            counts = np.add.reduceat(flips,regions,axis=1)
            other = pool & (ids[:,p]!=token) & (counts==counts[ref]).all(1)
            if gate:
                # The two observed paths must differ only at gate zero and one compensating gate.
                on = np.flatnonzero(other & local & flips[:,0])
                off = np.flatnonzero(other & local & ~flips[:,0])
                if not len(on) or not len(off):
                    continue
                lookup = {flips[i].tobytes():i for i in rng.permutation(off)}
                pairs = []
                for i in on:
                    for j in early[1:][~flips[i,early[1:]]]:
                        alt = flips[i].copy()
                        alt[0],alt[j] = False,True
                        if alt.tobytes() in lookup:
                            pairs.append((i,lookup[alt.tobytes()]))
                if not pairs:
                    continue
                a,b = pairs[rng.integers(len(pairs))]
            else:
                h,w = np.flatnonzero(other & (corpus==0)),np.flatnonzero(other & (corpus==1))
                if not len(h) or not len(w):
                    continue
                a,b = rng.choice(h),rng.choice(w)
            choices.append((r,p,ref,a,b))
            break
    return np.array(choices,dtype=int).reshape(-1,5)


def evaluate(tag,ids,valid,bank,native,batches,forward,rows,n,out):
    target = int(tag.split("-")[-1])
    # All HellaSwag donors and recipients stay inside the new source split.
    held = [batch for batch in batches if batch[0]<N]
    assert sorted(i for batch in held for i in batch)==list(range(N))
    profile.save_arrays(out/f"{tag}-held-ids.npz",ids=ids[:N])
    profile.evaluate(tag,ids[:N],valid[:N],bank[:N],native[:N],held,
                     forward,rows[:N],n[:N],out)
    for mode in ("gate","cross"):
        file = out/f"{tag}-{mode}.npz"
        if file.exists():
            continue
        choices = select(ids,valid,bank,target,mode=="gate")
        r,p,ref,a,b = choices.T
        print(tag,mode,"matched",len(r),flush=True)
        results = {}
        for label,source in zip(("same","a","b"),(ref,a,b)):
            routes = bank.copy()
            routes[r,p] = bank[source,p]
            loss = native.copy()
            for batch in batches:
                if not np.isin(batch,r).any():
                    continue
                def swap(gates,attention):
                    assert np.array_equal(gates.bool().cpu().numpy(),bank[batch])
                    return donor.torch.as_tensor(routes[batch],device=gates.device,dtype=gates.dtype)
                loss[batch] = forward(batch,swap)[2]
            assert np.isfinite(loss).all()
            results[label] = loss[r,p]-native[r,p]
            results[label+"_passage"] = (loss-native)[r].sum(1)
        profile.save_arrays(file,choices=choices,token=ids[r,p],donor_ids=ids[choices[:,2:],p[:,None]],
                            paths=bank[choices[:,[0,2,3,4]],p[:,None]],**results)


def summarize(rows,out):
    lines = ["Nats. Held-out P-S per scored target. Controls per matched immediate prediction.",
             "Gate A flips gate 0, B flips a compensating gate. Cross A=HellaSwag B=WikiText.",
             "Pointwise 95% source bootstrap, fixed fits and donors. Counts are matched fit-rows / possible."]
    for target in study.TARGETS:
        sums = {}
        for seed in study.SEEDS:
            tag = f"smol-{seed}-{target}"
            with np.load(out/f"{tag}-held-ids.npz") as saved:
                ids = saved["ids"]
            gaps,parts = [],[]
            for draw in profile.DRAWS:
                with np.load(out/f"{tag}-{draw}.npz") as z:
                    gaps.append(z["profile_passage"]-z["same_id_passage"])
                    tokens = z["tokens"]
                    r,p = z["positions"].T
                    immediate = z["profile_excess"]-z["same_id_excess"]
                    parts.append(np.bincount(r,weights=immediate*(ids[r,p]==260),minlength=N))
            gap = np.mean(gaps,0)
            lines.append(f"{tag} held-out P-S {gap.sum()/tokens.sum():.7f}")
            part = np.mean(parts,0)
            for label,value in [("all",gap),("260",part),("remaining",gap-part)]:
                sums.setdefault(("held",label,"P-S"),[]).append((value,tokens))
            for mode in ("gate","cross"):
                with np.load(out/f"{tag}-{mode}.npz") as z:
                    r = z["choices"][:,0]
                    assert len(np.unique(r))==len(r)
                    for group,keep in [("260",z["token"]==260),("other",z["token"]!=260)]:
                        for a,b in [("a","b"),("a","same"),("b","same")]:
                            count = np.bincount(r[keep],minlength=len(rows))
                            total = np.bincount(r[keep],weights=(z[a]-z[b])[keep],minlength=len(rows))
                            sums.setdefault((mode,group,a+"-"+b),[]).append((total,count))
        for corpus,start in [("Hella",0),("Wiki",N)]:
            _,groups = np.unique([g for _,g,_ in rows[start:start+N]],return_inverse=True)
            size = groups.max()+1
            rng = np.random.default_rng(SEED)
            weights = rng.multinomial(size,np.full(size,1/size),10000)
            for (mode,group,contrast),values in sums.items():
                if start and mode=="held":
                    continue
                total,count = np.sum(values,axis=0)[:,start:start+N]
                num,den = [weights@np.bincount(groups,weights=x) for x in (total,count)]
                ok = den>0
                label = f"{target} {corpus} {mode} {group} {contrast}"
                if not count.sum():
                    lines.append(label+" no matches")
                    continue
                ci = np.percentile(num[ok]/den[ok],[2.5,97.5]) if ok.all() else "sparse support"
                unit = "tokens" if mode=="held" else f"/{N*len(values)} fit-rows"
                lines.append(f"{label} {total.sum()/count.sum():.7f} {ci} {int(count.sum())} {unit}")
    report = "\n".join(lines)
    (out/"results.txt").write_text(report+"\n")
    print(report)


def check(rows):
    masks = [[1,1]]*6
    assert donor.scoring_batches(masks,4)==[[0,1,2,3],[4,5]]
    assert donor.scoring_batches(masks,4,3)==[[0,1,2],[3,4,5]]
    ids = np.zeros((2*N,3),int)
    ids[:,0] = np.arange(2*N)%10+260
    bank = np.zeros((2*N,3,6),bool)
    bank[np.arange(2*N),0,(np.arange(2*N)//10)%2] = True
    bank[::3,0] = False
    valid = ids>0
    native = np.zeros((2*N,2))
    def forward(batch,swap):
        gates = donor.torch.as_tensor(bank[batch])
        routes = swap(gates,None).numpy()
        assert ((routes!=bank[batch]).any(2).sum(1)<=1).all()
        return None,None,routes[:,:-1,0].astype(float)
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        batches = [list(range(0,N)),list(range(N,2*N))]
        evaluate("smol-42-30",ids,valid,bank,native,batches,forward,rows,np.ones(2*N,int),out)
        for mode in ("gate","cross"):
            with np.load(out/f"smol-42-30-{mode}.npz") as z:
                r,p,ref,a,b = z["choices"].T
                assert len(r)>0 and np.all(ids[r,p]==ids[ref,p])
                assert np.all(ids[a,p]!=ids[r,p]) and np.all(ids[b,p]!=ids[r,p])
                if mode=="gate":
                    assert np.all(bank[a,p,0]!=bank[r,p,0]) and np.all(bank[b,p,0]==bank[r,p,0])
                else:
                    assert (a<N).all() and (b>=N).all()
        for seed in study.SEEDS:
            for target in study.TARGETS:
                if (seed,target)!=(42,30):
                    for path in out.glob("smol-42-30-*.npz"):
                        shutil.copyfile(path,out/path.name.replace("42-30",f"{seed}-{target}"))
        summarize(rows,out)
        assert "50 Wiki cross" in (out/"results.txt").read_text()
    print("CPU checks passed")


@contextmanager
def prevent_idle_sleep():
    if sys.platform != "win32":
        yield
        return
    import ctypes
    set_state = ctypes.windll.kernel32.SetThreadExecutionState
    set_state.restype = ctypes.c_uint
    continuous, system_required = 0x80000000, 0x00000001
    previous = set_state(continuous | system_required)
    if not previous:
        raise OSError("Windows rejected the idle sleep request")
    try:
        yield
    finally:
        set_state(continuous | previous)


def main():
    if sys.argv[1:] not in ([],["--check"]):
        raise SystemExit("Usage: python -m new.experiments.tmlr_phase2 [--check]")
    DEST.mkdir(exist_ok=True)
    with FileLock(DEST/".lock",timeout=0):
        rows,model = prepare()
        if "--check" in sys.argv:
            return check(rows)
        jobs = [(seed,target) for seed in study.SEEDS for target in study.TARGETS
                if not all((DEST/f"smol-{seed}-{target}-{suffix}.npz").exists()
                           for suffix in (*profile.DRAWS,"held-ids","gate","cross"))]
        start = time.monotonic()
        with prevent_idle_sleep(), donor.sdpa_kernel(donor.SDPBackend.MATH):
            for i,(seed,target) in enumerate(jobs,1):
                print(f"Starting {i}/{len(jobs)} seed {seed} target {target}",flush=True)
                donor.run("smol",seed,target,root=profile.ROOTS["smol"],out=DEST,
                          model=model,profile_evaluator=evaluate,evaluation_rows=rows,batch_split=N)
                hours = (time.monotonic()-start)*(len(jobs)-i)/i/3600
                print(f"Completed {i}/{len(jobs)} this session, roughly {hours:.1f} hours left",flush=True)
        summarize(rows,DEST)


if __name__=="__main__":
    main()

