"""Predict immediate excess NLL on disjoint evaluation pools. NumPy only."""
from pathlib import Path
import csv
import numpy as np

base = Path("new/artifacts")
out = base/"tmlr-confirm"
names = ["mean","identity","structure","context","structure_context","combined"]


def records(folder,model,seed,target):
    for draw in range(20261205,20261208):
        with np.load(folder/f"{model}-{seed}-{target}-{draw}.npz") as z:
            if "grams" in z:
                for gram in z["grams"]:
                    yield gram,set(z["articles"])
                continue
            yield from raw_records(z)


def raw_records(z):
    r,p = z["positions"].T
    assert np.all(np.diff(r*128+p)>0)
    prior = np.arange(len(r))-np.searchsorted(r,r)
    for same,arm in enumerate(("profile","same_id")):
        bits = np.unpackbits(z[arm+"_flips"],axis=1,count=int(z["layers"]))
        np.testing.assert_array_equal(bits.sum(1),z["distance_bits"])
        y = z[arm+"_excess"]
        # Earlier replacements and position are available before scoring.
        x = np.column_stack([np.ones(len(r)),np.full(len(r),same),
                             p/128,prior/128,bits,y])
        assert np.isfinite(x).all()
        yield x.T@x,set(z["articles"])


def predict(model,target,test,offset):
    train = test_data = 0
    articles = set()
    for seed in (42,43,44):
        for gram,groups in records(Path("revision/profile") if Path("revision/profile").exists() else base/"tmlr-profile-bf16",model,seed,target):
            train += gram
            articles.update(groups)
        for gram,groups in records(out/test,model,seed+offset,target):
            assert articles.isdisjoint(groups)
            test_data += gram
    structural = list(range(4,len(train)-1))
    errors = []
    for cols in ([0],[0,1],[0]+structural,[0,2,3],[0,2,3]+structural,list(range(len(train)-1))):
        penalty = np.eye(len(cols))
        penalty[0,0] = 0
        beta = np.linalg.solve(train[np.ix_(cols,cols)]+penalty,train[cols,-1])
        residual = np.zeros(len(train))
        residual[cols] = beta
        residual[-1] = -1
        mse = residual@test_data@residual/test_data[0,0]
        assert mse>=0
        errors.append(mse)
    return [model,target,test,int(test_data[0,0]),*errors,100*(1-errors[-1]/errors[-2])]


if __name__=="__main__":
    with (out/"prediction.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model","target","test","predictions",*names,"identity_gain_pct"])
        for model in ("qwen","qwen3b","smol","tiny"):
            for target in (30,50):
                tests = [("hellaswag",0)]
                if model.startswith("qwen"):
                    tests.append(("fresh",3))
                if (out/"lambada/results.txt").exists():
                    tests.append(("lambada",0))
                for test,offset in tests:
                    row = predict(model,target,test,offset)
                    writer.writerow(row)
                    print(*row[:4],np.round(row[4:],7),flush=True)


