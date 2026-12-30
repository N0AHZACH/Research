"""Run from extracted supplement root or repository root."""
from pathlib import Path
import csv
import numpy as np
from tmlr_predict import out,predict

folder=out/"lambada"
indices,hashes=np.loadtxt(folder/"sample.csv",delimiter=",",dtype=str).T
assert len(set(indices))==len(set(hashes))==500
lines=(folder/"results.txt").read_text().splitlines()[1:]
assert len(lines)==8
for line in lines:
    model,target,*reference=line.split()
    means,coverage=[],[]
    for seed in (42,43,44):
        draws=[]
        for draw in range(20261205,20261208):
            with np.load(folder/f"{model}-{seed}-{target}-{draw}.npz") as z:
                np.testing.assert_array_equal(indices.astype(int),z["rows"])
                np.testing.assert_array_equal(hashes,z["articles"])
                assert (z["tokens"]>0).all()
                p,s=[np.unpackbits(z[a+"_flips"],axis=1,count=int(z["layers"])) for a in ("profile","same_id")]
                for region in np.array_split(np.arange(p.shape[1]),3):
                    np.testing.assert_array_equal(p[:,region].sum(1),s[:,region].sum(1))
                n=z["tokens"].sum()
                draws.append((z["profile_passage"].sum()-z["same_id_passage"].sum())/n)
                coverage.append(len(p)/n)
        means.append(np.mean(draws))
    np.testing.assert_allclose([*means,np.mean(means),np.std(means,ddof=1),np.mean(coverage)],np.array(reference,float),atol=1e-8)
    print(model,target,np.mean(means))
with (out/"prediction.csv").open() as f:
    records=list(csv.reader(f))[1:]
assert len(set(tuple(row[:3]) for row in records))==len(records)==20
for model,target,test,*expected in records:
    actual=predict(model,int(target),test,3 if test=="fresh" else 0)
    np.testing.assert_allclose(actual[3:],np.array(expected,float),atol=1e-8)
print("Verified 72 LAMBADA draws and 20 predictive comparisons")
