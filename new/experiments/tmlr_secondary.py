"""Secondary tests following the frozen Qwen run."""
from functools import partial
import subprocess
import sys
import numpy as np
from .tmlr_confirm import OUT, donor, model_path, profile, score, study


def mechanism(tag, ids, valid, bank, native, batches, forward, rows, n, out):
    hidden = np.empty((*ids.shape, captured[0].shape[-1]), dtype=np.float32)
    for batch, states in zip(batches, captured, strict=True):
        hidden[batch] = states
    captured.clear()

    def match(ids, valid, bank, draw):
        rng = np.random.default_rng(draw)
        fixed = np.zeros_like(valid)
        arms = {k:bank.copy() for k in ("same_low","other_low","same_high","other_high")}
        similarities = []
        for pos in range(ids.shape[1]):
            pool = np.flatnonzero(valid[:,pos])
            vectors = hidden[pool,pos]
            cosine = vectors @ vectors.T
            for i,row in enumerate(pool):
                same = ids[pool,pos]==ids[row,pos]
                if same.sum()<3:
                    continue
                dist = (bank[pool,pos]!=bank[row,pos]).sum(1)
                for d in rng.permutation(np.unique(dist[same & (dist>0)])):
                    a = np.flatnonzero(same & (dist==d))
                    b = np.flatnonzero(~same & (dist==d))
                    if min(len(a),len(b))<2:
                        continue
                    sim = cosine[i]
                    left,right = np.where(abs(sim[a,None]-sim[b])<=0.025)
                    if len(left)<2:
                        continue
                    pairs = np.column_stack((a[left],b[right]))
                    avg = sim[pairs].mean(1)
                    low = rng.choice(np.flatnonzero(avg<=avg.max()-0.10)) if np.ptp(avg)>=0.10 else None
                    if low is None:
                        continue
                    high = rng.choice(np.flatnonzero(avg>=avg[low]+0.10-1e-7))
                    sources = pairs[[low,high]].ravel()
                    assert len(set(sources))==4 and np.all(dist[sources]==d)
                    for arm,src in zip(arms.values(),sources):
                        arm[row,pos] = bank[pool[src],pos]
                    similarities.append(sim[sources])
                    fixed[row,pos] = True
                    break
        print(tag,draw,"cosines",np.mean(similarities,axis=0),flush=True)
        return fixed,arms,int(valid.sum()),int(fixed.sum())
    profile.evaluate(tag,ids,valid,bank,native,batches,forward,rows,n,out,matcher=match)


captured = []
def capture(module,args):
    captured.append(donor.F.normalize(args[0].float(),dim=-1).cpu().numpy())


mechanism.capture = capture


def run(rows,pin):
    # Load the evaluation code in a fresh process after the training phase.
    summarize("fresh")
    subprocess.run([sys.executable,"-u","-m","new.experiments.tmlr_secondary"],check=True)


def summarize(name):
    dest = OUT/name/"results.txt"
    analysis = OUT.parents[2]/"output/pdf/revision/crossed.py"
    args = [sys.executable,str(analysis) if analysis.exists() else "revision/crossed.py",str(OUT/name)]
    if name=="extended":
        args.append(str(profile.OUT))
    if name in ("extended","fresh","full"):
        text = subprocess.check_output(args,text=True)
    else:
        lines = []
        pairs = [("distance","same_id"),("profile","same_id")]
        if name=="mechanism":
            pairs = [("other_low","same_low"),("other_high","same_high")]
        for file in sorted(dest.parent.glob("*-20261205.npz")):
            tag = file.stem.rsplit("-",1)[0]
            values = []
            for draw in profile.DRAWS:
                with np.load(dest.parent/f"{tag}-{draw}.npz") as z:
                    values.append([(z[a+"_passage"]-z[b+"_passage"]).sum()/z["tokens"].sum()
                                   for a,b in pairs]+[len(z["positions"])])
            lines.append(tag+" "+str(np.mean(values,axis=0)))
        text = str(pairs)+" and mean changed positions\n"+"\n".join(lines)
    dest.write_text(text,encoding="utf8")
    print(name,text,flush=True)


if __name__=="__main__":
    pin = study.read(OUT/"protocol.json")
    full = donor.corpus(pin,"full")
    original = full[:500]
    second = [(i,str(i),t) for i,_,t in donor.corpus(pin,"hellaswag")]
    assert len({a for _,a,_ in full})==61 and len(second)==500
    unique = partial(profile.evaluate, matcher=partial(profile.matched_routes,unique=True))
    for name,rows,method in [("extended",original,profile.evaluate),("mechanism",original,mechanism),
                             ("unique",original,unique),("hellaswag",second,profile.evaluate),
                             ("full",full,profile.evaluate)]:
        for family,root in profile.ROOTS.items():
            if name=="extended" and family not in ("smol","qwen3b"):
                continue
            if name in ("mechanism","unique") and family not in ("qwen","qwen3b"):
                continue
            model = model_path(family,pin)
            for seed in (45,46) if name=="extended" else study.SEEDS:
                for target in study.TARGETS:
                    score(name,rows,family,seed,target,model,OUT if seed>=45 else root,method)
        summarize(name)

