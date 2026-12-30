"""Post hoc contiguous-deletion control at either skip target."""
import argparse
import hashlib
import math
from filelock import FileLock
import json
from .tmlr_review_backend import ROOT, OUT
from . import tmlr_study as study


def masks(layers,count):
    for start in range(layers-count+1):
        yield [int(not start <= i < start+count) for i in range(layers)]


def expand_validation(frozen):
    import pyarrow.parquet as pq
    from pathlib import Path
    from huggingface_hub.constants import HF_HUB_CACHE

    folder = Path(HF_HUB_CACHE)/"datasets--Salesforce--wikitext/snapshots"/frozen["dataset_revision"]/"wikitext-103-raw-v1"
    texts = pq.read_table(next(folder.glob("validation-*.parquet")), columns=["text"])["text"].to_pylist()
    rows, articles = [], []
    article = None
    for index, text in enumerate(texts):
        line = text.strip()
        if line.startswith("= ") and line.endswith(" =") and not line.startswith("= ="):
            article = index
        if len(text) > 100:
            rows.append([index, hashlib.sha256(text.encode()).hexdigest()])
            articles.append(article)
        if len(rows) == 500:
            break
    assert len(rows) == 500 and rows[:50] == frozen["splits"]["validation"]
    assert None not in articles and len(set(articles)) > len(set(articles[:50]))
    print("Validation articles at 50 and 500 passages:", len(set(articles[:50])), len(set(articles)))
    frozen["splits"]["validation"] = rows
    return dict(rows=rows, article_rows=articles, revision=frozen["dataset_revision"], models=frozen["models"])


def main(family="qwen", target=50, expanded=False):
    frozen=study.read(ROOT/"protocol.json")
    base = OUT
    if expanded:
        base = OUT.parent/"tmlr-validation500"
        base.mkdir(exist_ok=True)
        protocol = expand_validation(frozen)
        if study.cache(base/"validation.json", lambda: protocol) != protocol:
            raise ValueError("Expanded validation protocol changed")
    model=study.load_study_model(frozen,family)
    for seed in study.SEEDS:
        folder=base/f"contiguous-{family}-{seed}"
        folder.mkdir(exist_ok=True)
        old=ROOT/f"{family}-{seed}"
        meta=study.read(old/"dense/manifest.json")
        layers=meta["total_layers"]-meta["always_keep"]
        low = {"tiny": {30: 4, 50: 8}, "qwen": {30: 7, 50: 11}}[family][target]
        counts = (low, low+1)
        observed = study.read(old/f"native{target}.json")["routing"]["achieved_skip"] * layers
        assert counts[0] <= observed <= counts[1], (family,seed,observed)
        for count in counts:
            candidates=[]
            for start,mask in enumerate(masks(layers,count)):
                def validation():
                    return study.measure(study.arm(old/"dense",mask),model,frozen,"validation")["ppl"]["negative_log_likelihood"]
                loss=study.cache(folder/f"validation-{count}-{start}.json",validation)
                assert math.isfinite(loss)
                candidates.append((loss,start,mask))
            loss,start,mask=min(candidates)
            selection = dict(loss=loss,start=start,mask=mask)
            if expanded:
                previous = OUT/f"contiguous-{family}-{seed}"
                original = study.read(previous/f"selection-{count}.json")
                selection["original_start"] = original["start"]
                selection["original_mask_expanded_loss"] = candidates[original["start"]][0]
                print(family,seed,count,"start",original["start"],"->",start,flush=True)
                if study.cache(folder/f"selection-{count}.json",lambda:selection) != selection:
                    raise ValueError("Cached selection changed")
                if original["mask"] == mask:
                    record = study.read(previous/f"fixed{count}.json")
                    assert record["variant"]["keep_mask"] == mask
                    study.save(folder/f"fixed{count}.json",record)
                    continue
            else:
                study.save(folder/f"selection-{count}.json",selection)
            path=study.fit(folder,f"static{count}",model,frozen,seed,"stochastic_30",
                           ["--fixed-mask",json.dumps(mask),"--target-skip",str(count/layers)])
            record=study.cache(folder/f"fixed{count}.json",lambda:study.measure(study.arm(path,mask),model,frozen,"test"))
            print(seed,count,start,record["ppl"]["perplexity"],flush=True)

if __name__=="__main__":
    assert list(masks(3,2))==[[0,0,1],[1,0,0]]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family",choices=("tiny","qwen"),default="qwen")
    parser.add_argument("--target",type=int,choices=study.TARGETS,default=50)
    parser.add_argument("--expanded-all",action="store_true",help="Repeat all contiguous searches on 500 validation passages")
    args=parser.parse_args()
    if args.expanded_all:
        with FileLock(OUT.parent/"validation500.lock",timeout=0):
            for family in ("tiny","qwen"):
                for target in study.TARGETS:
                    main(family,target,expanded=True)
            print("Completed 24 expanded contiguous endpoints")
    else:
        main(args.family,args.target)
