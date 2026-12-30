"""Equal-distance and early/middle/late matching on common recipients."""
import csv
from pathlib import Path

import numpy as np
from filelock import FileLock
from huggingface_hub import snapshot_download

from . import tmlr_same_token_pilot as donor
from .tmlr_review_extension import REVISIONS, MODELS

OUT = donor.OUT.parent / "tmlr-profile-bf16"
ROOTS = {"tiny": donor.ROOT, "qwen": donor.ROOT,
         "smol": OUT.parent / "tmlr-extension-smol",
         "qwen3b": OUT.parent / "tmlr-qwen3b-4060-bf16"}
DRAWS = range(donor.SEED, donor.SEED + 3)
ARMS = ("same_id", "distance", "profile")


def matched_routes(ids, valid, bank, draw, *, unique=False):
    eligible, arms = donor.interventions(ids, valid, bank, draw)
    same = arms["same_id"]
    distance = bank.copy()
    profile = bank.copy()
    fixed = np.zeros_like(eligible)
    regions = np.array_split(np.arange(bank.shape[-1]), 3)
    rng = np.random.default_rng(draw)
    profile_rng = np.random.default_rng([draw, 1])
    available = 0
    for pos in range(ids.shape[1]):
        pool = np.flatnonzero(eligible[:, pos])
        used_profile, used_distance = set(), set()
        for row in rng.permutation(pool) if unique else pool:
            native = bank[row, pos]
            changes = same[row, pos] != native
            if not changes.any():
                continue
            candidates = pool[(ids[pool, pos] != ids[row, pos]) &
                              ((bank[pool, pos] != native).sum(1) == changes.sum())]
            if not candidates.size:
                continue
            available += 1
            # Preserve the original distance draw before filtering for common support.
            chosen = rng.choice(candidates)
            flips = bank[candidates, pos] != native
            keep = np.ones(len(candidates), dtype=bool)
            for region in regions:
                keep &= flips[:, region].sum(1) == changes[region].sum()
            if unique:
                keep &= ~np.isin(candidates, list(used_profile))
                free = candidates[~np.isin(candidates, list(used_distance))]
                if not len(free):
                    continue
                chosen = rng.choice(free)
            if keep.any():
                fixed[row, pos] = True
                distance[row, pos] = bank[chosen, pos]
                source = profile_rng.choice(candidates[keep])
                profile[row, pos] = bank[source, pos]
                if unique:
                    used_profile.add(source)
                    used_distance.add(chosen)
        if unique:
            assert len(used_profile) == len(used_distance) == fixed[:,pos].sum()
    same[~fixed] = bank[~fixed]
    routes = dict(same_id=same, distance=distance, profile=profile)
    for route in routes.values():
        assert np.array_equal((route != bank).any(2), fixed)
        assert np.array_equal((route != bank).sum(2), (same != bank).sum(2))
    for region in regions:
        assert np.array_equal((profile != bank)[:, :, region].sum(2),
                              (same != bank)[:, :, region].sum(2))
    return fixed, routes, int(eligible.sum()), available


def save_arrays(path, **arrays):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def evaluate(tag, ids, valid, bank, native_tokens, batches, forward, rows, n, out, matcher=matched_routes):
    for draw in DRAWS:
        dest = out / f"{tag}-{draw}.npz"
        if dest.exists():
            continue
        fixed, routes, eligible, available = matcher(ids, valid, bank, draw)
        assert fixed.any() and not fixed[:, -1].any()
        mask = fixed[:, :-1]
        arrays = dict(eligible=eligible, available=available, tokens=n,
                      rows=[r[0] for r in rows], articles=[r[1] for r in rows],
                      positions=np.argwhere(mask), layers=bank.shape[2],
                      distance_bits=(next(iter(routes.values())) != bank).sum(2)[fixed])
        for arm, route in routes.items():
            file = out / f"{tag}-{draw}-{arm}.progress.npz"
            flips = np.packbits((route != bank)[fixed], axis=1)
            delta = np.zeros_like(native_tokens)
            start = 0
            if file.exists():
                with np.load(file) as saved:
                    assert np.array_equal(saved["flips"], flips)
                    assert np.array_equal(saved["positions"], arrays["positions"])
                    assert np.array_equal(saved["native"], native_tokens)
                    delta[:] = saved["delta"]
                    start = int(saved["completed"])
            print(tag, draw, arm, start, "/", len(batches), flush=True)
            for index in range(start, len(batches)):
                batch = batches[index]
                def swap(gates, attention):
                    actual = gates.bool().cpu().numpy()
                    if not np.array_equal(actual, bank[batch]):
                        raise RuntimeError(
                            f"{tag} draw {draw} arm {arm}: native gates changed at batch "
                            f"{index+1}/{len(batches)}, rows {batch}. Last saved batch: {start}. "
                            "Stopping before scoring this batch."
                        )
                    return donor.torch.as_tensor(route[batch], device=gates.device, dtype=gates.dtype)
                _, _, loss = forward(batch, swap)
                delta[batch] = loss - native_tokens[batch]
                if (index + 1) % 25 == 0 or index + 1 == len(batches):
                    assert np.isfinite(delta).all()
                    save_arrays(file, flips=flips, positions=arrays["positions"], native=native_tokens,
                                delta=delta, completed=index+1)
                    start = index+1
                    print(tag, draw, arm, index+1, "/", len(batches), flush=True)
            arrays[arm+"_flips"] = flips
            arrays[arm+"_excess"] = delta[mask]
            arrays[arm+"_passage"] = delta.sum(1)
        save_arrays(dest, **arrays)
        for arm in routes:
            (out / f"{tag}-{draw}-{arm}.progress.npz").unlink(missing_ok=True)


def summarize(out, tags):
    records = []
    for tag in tags:
        draws = []
        for draw in DRAWS:
            with np.load(out / f"{tag}-{draw}.npz") as data:
                x = data["distance_bits"]
                assert len(x) == len(data["positions"]) and np.all(x > 0)
                assert len(data["tokens"]) == 500
                stats = dict(retained=len(x)/int(data["available"]), changed=len(x))
                for arm in ARMS:
                    y = data[arm+"_excess"]
                    assert y.shape == x.shape and np.isfinite(y).all()
                    stats[arm+"_slope"] = np.polyfit(x, y, 1)[0] if np.ptp(x) else np.nan
                    if arm != "same_id":
                        gap = data[arm+"_passage"] - data["same_id_passage"]
                        stats[arm+"_gap"] = gap.sum()/data["tokens"].sum()
                        stats[arm+"_position_gap"] = (y-data["same_id_excess"]).mean()
                        stats[arm+"_identical"] = np.all(data[arm+"_flips"] == data["same_id_flips"],axis=1).mean()
                draws.append(stats)
        records.append(dict(checkpoint=tag, **{k:np.mean([r[k] for r in draws]) for k in draws[0]}))
    with (out/"summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def self_check():
    ids = np.array([[1], [1], [2], [2]])
    bank = np.zeros((4, 1, 6), dtype=bool)
    bank[1, 0, 0] = bank[2, 0, 1] = bank[3, 0, 5] = True
    fixed, routes, eligible, available = matched_routes(ids, ids > 0, bank, donor.SEED)
    assert eligible == 4 and available == 3
    assert fixed[0, 0] and np.array_equal(routes["profile"][0], bank[2])
    assert not fixed[1, 0] and not fixed[2, 0]


def main():
    self_check()
    donor.self_check()
    OUT.mkdir(exist_ok=True)
    tags = []
    with FileLock(OUT/".lock", timeout=0), donor.sdpa_kernel(donor.SDPBackend.MATH):
        for family, root in ROOTS.items():
            pin = donor.study.read(root/"protocol.json")
            repo = MODELS.get(family) or donor.study.MODELS[family]
            revision = REVISIONS.get(family) or pin["models"][family]
            model = snapshot_download(repo, revision=revision, local_files_only=True,
                                      allow_patterns=["*.safetensors","*.json","*.model","*.txt","*.jinja"])
            for seed in donor.study.SEEDS:
                for target in donor.study.TARGETS:
                    tag = f"{family}-{seed}-{target}"
                    tags.append(tag)
                    fit = root/f"{family}-{seed}"/f"dlr{target}"
                    if donor.study.read(fit/"manifest.json")["precision"] != "torch.bfloat16":
                        raise ValueError(f"Expected a BF16 fit: {fit}")
                    if all((OUT/f"{tag}-{d}.npz").exists() for d in DRAWS):
                        continue
                    for name, digest in donor.study.read(fit/"hashes.json").items():
                        assert donor.ev.file_sha256(fit/name) == digest, fit
                    print("Evaluating", tag, flush=True)
                    donor.run(family, seed, target, root=root, out=OUT, model=model,
                              batch_size=1 if family=="qwen3b" else 4, profile_evaluator=evaluate)
        summarize(OUT, tags)
        print("Complete", OUT/"summary.csv")


if __name__ == "__main__":
    main()
