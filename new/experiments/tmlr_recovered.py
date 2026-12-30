import hashlib
import json
from pathlib import Path
import numpy as np

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

root = Path("T4-measurements/tmlr-extension-qwen3b")
test = read(root/"protocol.json")["splits"]["test"]
assert test == read(Path("new/artifacts/tmlr-fresh-20261123-170440/protocol.json"))["splits"]["test"]
assert len(test) == 500
revision = read(root/"model.json")["revision"]
results = []
for path in sorted(root.glob("qwen3b-*/native*.json")):
    seed = int(path.parent.name.split("-")[-1])
    target = int(path.stem[6:])
    fit = path.parent/f"dlr{target}"
    manifest = read(fit/"manifest.json")
    assert manifest["seed"] == seed and manifest["target_skip"] == target/100
    assert manifest["precision"] == "torch.float16" and revision in manifest["model_name"]
    hashes = read(fit/"hashes.json")
    assert len(hashes) == 5
    for name, digest in hashes.items():
        if not name.endswith(".json"):
            continue
        assert hashlib.sha256((fit/name).read_bytes()).hexdigest() == digest
    native = read(path)
    examples = native["ppl"]["examples"]
    assert [r[0] for r in examples] == [r[1] for r in test]
    counts = np.array([r[1] for r in examples])
    base = np.array([r[2] for r in examples])
    ppl = np.exp(base.sum()/counts.sum())
    np.testing.assert_allclose(ppl,native["ppl"]["perplexity"],rtol=1e-5)
    result = dict(seed=seed,target=target,ppl=ppl,skip=native["routing"]["achieved_skip"])
    for kind in ("shuffle","sequence_shuffle"):
        values = []
        for draw in (11,22,33):
            other = read(path.parent/f"{kind}{target}_{draw}.json")
            rows = other["ppl"]["examples"]
            assert [r[:2] for r in rows] == [r[:2] for r in examples]
            np.testing.assert_allclose(native["routing"]["per_layer_activity"],other["routing"]["per_layer_activity"],atol=1e-6)
            values.append((sum(r[2] for r in rows)-base.sum())/counts.sum())
        result[kind] = np.mean(values)
    contrasts = []
    for draw in (20261205,20261206,20261207):
        suffix = "" if draw==20261205 else f"-draw-{draw}"
        file = root/f"changed-position-qwen3b-{seed}-{target}{suffix}.json"
        if not file.exists():
            continue
        data = read(file)
        assert [data[k] for k in ("family","training_seed","target","draw")] == ["qwen3b",seed,target,draw]
        rows = data["rows"]
        assert [r["row"] for r in rows] == [r[0] for r in test]
        np.testing.assert_array_equal([r["tokens"] for r in rows], counts)
        np.testing.assert_array_equal([r["native_nll_sum"] for r in rows],base)
        articles = [r["article"] for r in rows]
        if contrasts:
            assert articles == first
        first = articles
        effects = []
        for arm in ("same_id","unrestricted","bit_flip"):
            delta = np.array([r[arm]["nll_sum"] for r in rows])-base
            np.testing.assert_allclose(delta.sum()/counts.sum(),data["summary"][arm]["mean"])
            effects.append(delta)
        contrasts.append(effects)
    result["draws"] = len(contrasts)
    if contrasts:
        same, unrestricted, flip = np.mean(contrasts,axis=0)
        _, group = np.unique(first,return_inverse=True)
        weights = np.bincount(group,weights=counts)
        ix = np.random.default_rng(20261205).integers(len(weights),size=(10000,len(weights)))
        sums = np.bincount(group,weights=unrestricted-same)
        result["gain_interval"] = np.quantile(sums[ix].sum(1)/weights[ix].sum(1),[.025,.975]).tolist()
        result["same_unrestricted_flip"] = [a.sum()/counts.sum() for a in (same,unrestricted,flip)]
        result["draw_gains"] = [(b-a).sum()/counts.sum() for a,b,_ in contrasts]
    results.append(result)
    print(seed,target,result["gain_interval"],min(result["draw_gains"]))
import csv
assert len(results)==6 and all(r["draws"]==3 for r in results)
with (root.parent/"summary.csv").open() as f:
    for row in csv.DictReader(f):
        r, = [a for a in results if a["seed"]==int(row["seed"]) and a["target"]==int(row["target"])]
        np.testing.assert_allclose([r["ppl"],r["skip"],*r["same_unrestricted_flip"],r["shuffle"],r["sequence_shuffle"]],
            [float(row[k]) for k in ("ppl","skip","same_id","unrestricted","bit_flip","shuffle","sequence_shuffle")],rtol=1e-5)
Path("output/qwen3b-recovered.json").write_text(json.dumps(results,indent=2,allow_nan=False))
