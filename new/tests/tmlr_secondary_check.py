"""CPU check for the four similarity arms and one-to-one matching."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from new.experiments import tmlr_secondary as test

test.profile.self_check()
ids = np.array([[1,0],[1,0],[1,0],[2,0],[2,0]])
bank = np.zeros((5,2,6),dtype=bool)
bank[1:,0,0] = True
states = torch.tensor([[1.,0.],[1.,0.],[0.,1.],[1.,0.],[0.,1.]])
test.capture(None,(states[:,None,:].expand(-1,2,-1),))
test.profile.matched_routes(ids,ids>0,bank,1,unique=True)

def forward(batch, swap):
    gates = torch.tensor(bank[batch])
    changed = swap(gates,None)
    assert changed[0,0,0]
    return gates,None,np.zeros((5,1))

with TemporaryDirectory() as folder:
    test.mechanism("toy",ids,ids>0,bank,np.zeros((5,1)),[list(range(5))],forward,
                   [(i,str(i)) for i in range(5)],np.ones(5),Path(folder))
    for draw in test.profile.DRAWS:
        with np.load(Path(folder)/f"toy-{draw}.npz") as data:
            assert data["positions"].tolist()==[[0,0]]
            for arm in ("same_low","same_high","other_low","other_high"):
                assert not data[arm+"_passage"].any()

