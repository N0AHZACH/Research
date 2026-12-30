"""Train the full-depth distilled controls and extend validation-only static selection."""
import json
import math
import torch
from .tmlr_review_backend import ROOT, OUT
from . import evaluate as ev
from . import tmlr_study as study


def run(*, dense_only=False):
    frozen=study.read(ROOT/"protocol.json")
    for family in study.MODELS:
        model=study.load_study_model(frozen,family)
        study.cache(OUT/f"base-{family}.json",lambda:study.measure(dict(name="base",type="base"),model,frozen,"test"))
        for seed in study.SEEDS:
            folder=OUT/f"{family}-{seed}"
            folder.mkdir(exist_ok=True)
            old=ROOT/f"{family}-{seed}"
            meta=study.read(old/"dense/manifest.json")
            layers=meta["total_layers"]-meta["always_keep"]
            keep=[1]*layers
            def adapt(name,mask):
                return study.fit(folder,name,model,frozen,seed,"stochastic_30",
                        ["--fixed-mask",json.dumps(mask),"--target-skip",str(mask.count(0)/layers)])
            dense=adapt("distilled",keep)
            study.cache(folder/"distilled.json",lambda:study.measure(study.arm(dense),model,frozen,"test"))
            if dense_only:
                continue
            ranking=sorted(range(layers),key=lambda i:study.read(old/f"leave_out_{i}.json")["ppl"]["negative_log_likelihood"])
            # Retain the original endpoints. For missed brackets, use observed depth only
            # to add a deletion count. Held-out losses never choose the mask.
            depths=set()
            for t in study.TARGETS:
                d=layers*study.read(old/f"cal{t}.json")["routing"]["achieved_skip"]
                observed=layers*study.read(old/f"native{t}.json")["routing"]["achieved_skip"]
                depths.update((math.floor(d),math.ceil(d),math.floor(observed),math.ceil(observed)))
            for k in sorted(depths):
                selection=folder/f"static{k}_selection.json"
                if not selection.exists():
                    # Iteratively improve the archived best mask by substituting the weakest
                    # four selected and the next six excluded singleton-ranked blocks.
                    prior=old/f"static{k}_selection.json"
                    selected=set(i for i,v in enumerate(study.read(prior)["keep_mask"]) if not v) if prior.exists() else set(ranking[:k])
                    loaded=ev.load_variant(dict(model_id=model,merge_lora=False,attention_implementation="sdpa"),
                                           study.arm(old/"dense",[int(i not in selected) for i in range(layers)]))
                    cfg=dict(device="cuda",batch_size=4,log_samples=True,perplexity=dict(dataset=study.DATA,
                        config="wikitext-103-raw-v1",split="validation",revision=frozen["dataset_revision"],
                        samples=50,max_length=128,length_matched_batches=True))
                    history=[]
                    try:
                        def loss(indices):
                            suffix="_".join(map(str,sorted(indices)))
                            archived=old/f"static_search_{suffix}.json"
                            path=folder/f"val_{suffix}.json"
                            if archived.exists():
                                return study.read(archived)["ppl"]["negative_log_likelihood"]
                            def evaluate():
                                loaded.keep_mask=[int(i not in indices) for i in range(layers)]
                                ppl,_=ev.evaluate_perplexity(loaded,cfg)
                                assert [x[0] for x in ppl["examples"]]==[h for _,h in frozen["splits"]["validation"]]
                                return ppl["negative_log_likelihood"]
                            return study.cache(path,evaluate)
                        current=loss(selected)
                        for _ in range(3):
                            candidates=[(loss((selected-{a})|{b}),a,b) for a in [i for i in ranking if i in selected][-4:]
                                        for b in [i for i in ranking if i not in selected][:6]]
                            best,a,b=min(candidates)
                            history.append(dict(start=current,best=best,trials=len(candidates)))
                            if best>=current:
                                break
                            selected=(selected-{a})|{b}
                            current=best
                    finally:
                        ev.cleanup_loaded(loaded)
                    study.save(selection,dict(keep_mask=[int(i not in selected) for i in range(layers)],history=history,selection_nll=current))
                mask=study.read(selection)["keep_mask"]
                oldsel=old/f"static{k}_selection.json"
                if oldsel.exists() and mask==study.read(oldsel)["keep_mask"]:
                    study.cache(folder/f"fixed{k}.json",lambda:study.read(old/f"fixed{k}.json"))
                else:
                    checkpoint=adapt(f"static{k}",mask)
                    study.cache(folder/f"fixed{k}.json",lambda:study.measure(study.arm(checkpoint,mask),model,frozen,"test"))

if __name__=="__main__":
    run()


