"""Additional teacher-forced interventions on pinned WikiText and HellaSwag contexts."""
from collections import Counter
from itertools import permutations
import hashlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub.constants import HF_HUB_CACHE
from torch.nn.attention import sdpa_kernel, SDPBackend
from .tmlr_review_backend import ROOT, OUT
from . import tmlr_study as study
from . import evaluate as ev


def corpus(frozen, name):
    hub = Path(HF_HUB_CACHE)
    if name == "hellaswag":
        file = hub / "datasets--Rowan--hellaswag/snapshots/218ec52e09a7e7462a5400043bb9a69a41d06b76/data/validation-00000-of-00001.parquet"
        texts = pq.read_table(file, columns=["ctx"]).column(0).to_pylist()
        return [(i, None, t) for i,t in enumerate(texts) if len(t)>100][:500]
    folder = hub / "datasets--Salesforce--wikitext/snapshots" / frozen["dataset_revision"] / "wikitext-103-raw-v1"
    texts = pq.read_table(next(folder.glob("test-*.parquet")),columns=["text"]).column(0).to_pylist()
    selected = []
    article = None
    for i,t in enumerate(texts):
        line = t.strip()
        if line.startswith("= ") and line.endswith(" =") and not line.startswith("= ="):
            article = line
        if len(t)>100:
            assert article
            selected.append((i,article,t))
    assert [[i,hashlib.sha256(t.encode()).hexdigest()] for i,_,t in selected[:500]] == frozen["splits"]["test"]
    return selected


def donor_indices(mask, hidden, rng):
    # Optimize a one-to-one derangement over at most four eligible rows per position.
    keep = mask.cpu().numpy().astype(bool)
    size, length = keep.shape
    random, matched = (np.broadcast_to(np.arange(size)[:,None], keep.shape).copy() for _ in range(2))
    h = F.normalize(hidden.float(),dim=-1).transpose(0,1)
    sim = (h @ h.transpose(1,2)).cpu().numpy()
    for group in np.unique(keep.T,axis=0):
        rows = np.flatnonzero(group)
        pos = np.flatnonzero((keep.T==group).all(axis=1))
        if len(rows)<2:
            continue
        candidates = np.array([p for p in permutations(rows) if all(a!=b for a,b in zip(rows,p))])
        score = sim[pos[:,None,None], rows[None,None,:], candidates[None,:,:]].sum(-1)
        matched[np.ix_(rows,pos)] = candidates[score.argmax(1)].T
        random[np.ix_(rows,pos)] = candidates[rng.integers(len(candidates),size=len(pos))].T
    assert np.array_equal(np.sort(random,axis=0),np.sort(matched,axis=0))
    assert np.all(np.sort(matched,axis=0)==np.arange(size)[:,None])
    return [torch.as_tensor(d,device=mask.device) for d in (random,matched)]


def score(loaded, rows, detailed, frequencies=None, progress=None):
    tok = loaded.tokenizer
    data = tok([t for _,_,t in rows],truncation=True,max_length=128,padding="max_length",return_tensors="pt")
    batches = ev.length_matched_batches(data.attention_mask.tolist(),4)
    rng=np.random.default_rng(20261203)
    counts=Counter()
    strata=Counter()
    loaded.model.eval()
    records=[]
    start=0
    if progress and progress.exists():
        saved=study.read(progress)
        records=saved["rows"]
        start=saved["next_batch"]
        assert [r["index"] for r in records]==[rows[i][0] for batch in batches[:start] for i in batch]
        counts.update({int(k):v for k,v in saved["counts"].items()})
        strata.update(saved["strata"])
        rng.bit_generator.state=saved["rng"]
    captured={}
    def capture(module, args):
        captured["h"]=args[0]
    handle=loaded.router.register_forward_pre_hook(capture)
    try:
        for j_batch in range(start,len(batches)):
            batch=batches[j_batch]
            ids=data.input_ids[batch].cuda()
            mask=data.attention_mask[batch].cuda()
            target=ids[:,1:].masked_fill(mask[:,1:]==0,-100)
            def evaluate(transform=None):
                out,g=ev.routed_forward(torch,loaded,ids,mask,gate_transform=transform)
                loss=F.cross_entropy(out.logits[:,:-1].float().transpose(1,2),target,reduction="none")
                return loss.cpu().numpy(),g
            native,g=evaluate()
            # One intervention at position 16 (zero-based) leaves its entire prefix native.
            random,matched=donor_indices(mask,captured["h"],rng)
            pos=torch.arange(ids.shape[1],device=ids.device)
            if detailed:
                valid=g[mask.cpu().bool()].bool().numpy()
                bits=valid.astype(np.int64) @ (1<<np.arange(valid.shape[1]))
                mask_np=mask.cpu().bool().numpy()
                positions=np.broadcast_to(np.arange(ids.shape[1]),mask_np.shape)[mask_np]
                freq=frequencies[ids.cpu().numpy()[mask_np]]
                # Equal-width position bins and frequency bands measured only on the adaptation rows.
                for label,bins in (("position",positions//32),("frequency",np.digitize(freq,[1,10,100]))):
                    for ix in np.unique(bins):
                        pick=bins==ix
                        strata[f"{label}{ix}_tokens"]+=int(pick.sum())
                        strata[f"{label}{ix}_dropped"]+=int((~valid[pick]).sum())
                u,n=np.unique(bits,return_counts=True)
                counts.update(dict(zip(map(int,u),map(int,n))))
            values={}
            for kind,donor in ([("random",random),("matched",matched),("single",random)] if detailed else [("random",random)]):
                def swap(gates, attention):
                    exchanged=gates[donor,pos]
                    if kind=="single":
                        result=gates.clone()
                        result[:,16]=exchanged[:,16]
                        return result
                    return exchanged
                loss,altered=evaluate(swap)
                assert torch.equal(g.sum(0),altered.sum(0))
                dist=(g!=altered).sum(-1)
                values[kind]=(loss,dist)
            for j,i in enumerate(batch):
                n=int(mask[j].sum())-1
                rec=dict(index=rows[i][0],article=rows[i][1],n=n,native=float(native[j].sum()))
                for kind,(loss,dist) in values.items():
                    rec[kind]=float(loss[j].sum())
                    rec[kind+"_hamming"]=int(dist[j,:n+1].sum())
                    if kind=="single" and n>16:
                        assert np.allclose(loss[j,:16],native[j,:16],atol=1e-5)
                        rec["direct"]=float(loss[j,16]-native[j,16])
                records.append(rec)
            if progress and (j_batch+1)%32==0:
                study.save(progress,dict(next_batch=j_batch+1,rows=records,counts=counts,strata=strata,
                                         rng=rng.bit_generator.state))
    finally:
        handle.remove()
    assert len(records)==len(rows) and len({r["index"] for r in records})==len(rows)
    return dict(rows=records,route_counts=counts,strata=strata)



def backend_comparison(loaded, frozen):
    # Preserve production batch shapes; pair valid gate bits across backends.
    from contextlib import nullcontext
    folder=Path(HF_HUB_CACHE)/"datasets--Salesforce--wikitext/snapshots"/frozen["dataset_revision"]/"wikitext-103-raw-v1"
    texts=pq.read_table(next(folder.glob("validation*.parquet")),columns=["text"]).column(0).to_pylist()
    passages=[texts[i] for i,_ in frozen["splits"]["validation"]]
    assert [hashlib.sha256(t.encode()).hexdigest() for t in passages]==[h for _,h in frozen["splits"]["validation"]]
    data=loaded.tokenizer(passages,truncation=True,max_length=128,padding="max_length",return_tensors="pt")
    loaded.model.eval()
    result=Counter()
    for batch in ev.length_matched_batches(data.attention_mask.tolist(),4):
        ids=data.input_ids[batch].cuda()
        mask=data.attention_mask[batch].cuda()
        outputs=[]
        for backend in ("default","math"):
            with nullcontext() if backend=="default" else sdpa_kernel(SDPBackend.MATH):
                out,g=ev.routed_forward(torch,loaded,ids,mask)
            targets=ids[:,1:].masked_fill(mask[:,1:]==0,-100)
            nll=F.cross_entropy(out.logits[:,:-1].float().transpose(1,2),targets,reduction="sum")
            outputs.append(g[mask.cpu().bool()])
            result[backend+"_loss"]+=float(nll)
        flips=outputs[0]!=outputs[1]
        result.update(dict(bits=flips.numel(),flips=int(flips.sum()),vectors=len(flips),
                           changed_vectors=int(flips.any(-1).sum()),scored=int((targets!=-100).sum())))
    return result


def main():
    frozen=study.read(ROOT/"protocol.json")
    with torch.inference_mode():
        for family in study.MODELS:
            model=study.load_study_model(frozen,family)
            cfg=dict(model_id=model,attention_implementation="sdpa",merge_lora=False)
            basepath=OUT/f"base-{family}.json"
            study.cache(basepath,lambda:study.measure(dict(name="base",type="base"),model,frozen,"test"))
            folder=Path(HF_HUB_CACHE)/"datasets--Salesforce--wikitext/snapshots"/frozen["dataset_revision"]/"wikitext-103-raw-v1"
            train=pq.ParquetFile(next(folder.glob("train-00000*.parquet"))).read_row_group(0,columns=["text"]).column(0).to_pylist()
            texts=[train[i] for i,_ in frozen["splits"]["train"]]
            assert [hashlib.sha256(t.encode()).hexdigest() for t in texts]==[h for _,h in frozen["splits"]["train"]]
            from transformers import AutoTokenizer
            tok=AutoTokenizer.from_pretrained(model)
            frequencies=np.bincount(tok("\n\n".join(texts)).input_ids,minlength=len(tok))
            for seed in study.SEEDS:
                for target in study.TARGETS:
                    loaded=ev.load_variant(cfg,study.arm(ROOT/f"{family}-{seed}"/f"dlr{target}"))
                    try:
                        study.cache(OUT/f"cal-backend-{family}-{seed}-{target}.json",lambda:backend_comparison(loaded,frozen))
                        for name in ("original","hellaswag","full"):
                            path=OUT/f"{name}-{family}-{seed}-{target}.json"
                            if path.exists():
                                continue
                            rows=corpus(frozen,name)
                            if name=="original":
                                rows=rows[:500]
                            print(path,len(rows),flush=True)
                            with sdpa_kernel(SDPBackend.MATH):
                                study.save(path,score(loaded,rows,name=="original",frequencies,path.with_suffix(".progress.json")))
                            path.with_suffix(".progress.json").unlink(missing_ok=True)
                    finally:
                        ev.cleanup_loaded(loaded)

if __name__=="__main__":
    main()
