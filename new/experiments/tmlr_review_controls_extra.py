"""Post hoc validation lookup and layer-wise shuffle on the original checkpoints."""
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub.constants import HF_HUB_CACHE


def shuffled(bank, valid, seed, independent):
    rng = np.random.default_rng(seed)
    result = bank.copy()
    for pos in range(valid.shape[1]):
        rows = np.flatnonzero(valid[:, pos])
        if len(rows) < 2:
            continue
        if independent:
            for layer in range(bank.shape[2]):
                order = rng.permutation(rows)
                result[order, pos, layer] = bank[np.roll(order, 1), pos, layer]
        else:
            order = rng.permutation(rows)
            result[order, pos] = bank[np.roll(order, 1), pos]
    assert np.array_equal(result.sum(0), bank.sum(0))
    assert np.array_equal(result[~valid], bank[~valid])
    return result


def lookup(loaded, frozen, ids, valid, bank, ev, torch, *, batch_size=4):
    folder = Path(HF_HUB_CACHE)/"datasets--Salesforce--wikitext/snapshots"/frozen["dataset_revision"]/"wikitext-103-raw-v1"
    texts = pq.read_table(next(folder.glob("validation-*.parquet")),columns=["text"])["text"].to_pylist()
    selected = [(i,t) for i,t in enumerate(texts) if len(t)>100][:500]
    assert len(selected)==500
    assert [[i,hashlib.sha256(t.encode()).hexdigest()] for i,t in selected[:50]] == frozen["splits"]["validation"]
    data = loaded.tokenizer([t for _,t in selected],truncation=True,max_length=128,padding="max_length",return_tensors="pt")
    table = defaultdict(Counter)
    overall = Counter()
    for batch in ev.length_matched_batches(data.attention_mask.tolist(),batch_size):
        tokens = data.input_ids[batch]
        mask = data.attention_mask[batch]
        _, routes = ev.routed_forward(torch,loaded,tokens.cuda(),mask.cuda())
        for token, route in zip(tokens[mask.bool()].tolist(),routes.cpu().bool()[mask.bool()].tolist(),strict=True):
            table[token][tuple(route)] += 1
            overall[tuple(route)] += 1
    def mode(counts):
        return min(counts,key=lambda route:(-counts[route],route))
    fallback = mode(overall)
    result = bank.copy()
    known = np.isin(ids,list(table)) & valid
    for token in np.unique(ids[valid]):
        result[(ids==token)&valid] = mode(table[token]) if token in table else fallback
    return result, int(known.sum())
