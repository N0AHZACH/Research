"""Same-token donor pilot on the original 500 WikiText passages (one trained checkpoint per run)."""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .tmlr_review_routes import ROOT, OUT, corpus, ev, study

SEED = 20261205


def interventions(ids, valid, native, seed):
    rng = np.random.default_rng(seed)
    eligible = np.zeros(ids.shape, dtype=bool)
    same = native.copy()
    unrestricted = native.copy()
    for pos in range(ids.shape[1]):
        rows = np.flatnonzero(valid[:, pos])
        tokens = ids[rows, pos]
        for token in np.unique(tokens):
            group = rows[tokens == token]
            if len(group) < 2:
                continue
            order = rng.permutation(group)
            same[order, pos] = native[np.roll(order, 1), pos]
            eligible[group, pos] = True
        order = rng.permutation(np.flatnonzero(eligible[:, pos]))
        unrestricted[order, pos] = native[np.roll(order, 1), pos]
    # Match each recipient's same-ID Hamming distance, without enforcing layer usage.
    distance = (same != native).sum(axis=2)
    rank = rng.random(native.shape).argsort(axis=2).argsort(axis=2)
    flipped = native ^ (rank < distance[:, :, None])
    for routes in (same, unrestricted):
        assert np.array_equal(routes.sum(axis=0), native.sum(axis=0))
    assert np.array_equal((flipped != native).sum(axis=2), distance)
    return eligible, {"same_id": same, "unrestricted": unrestricted, "bit_flip": flipped}


def self_check():
    ids = np.array([[2,4],[2,5],[3,6],[3,4]])
    valid = np.array([[1,1],[1,1],[1,1],[1,0]], dtype=bool)
    native = np.broadcast_to(np.eye(4, dtype=bool)[:,None,:], (4,2,4)).copy()
    eligible, arms = interventions(ids, valid, native, SEED)
    assert eligible[:,0].all() and not eligible[:,1].any()
    assert np.array_equal(arms["same_id"][:,0], native[[1,0,3,2],0])
    for arm in arms.values():
        assert np.array_equal(arm[:,1], native[:,1])
        assert (arm[:,0] != native[:,0]).any(axis=1).all()


def scoring_batches(masks, batch_size, split=None):
    if split is None:
        return ev.length_matched_batches(masks, batch_size)
    # Capture and replay each corpus at identical batch shapes.
    batches = ev.length_matched_batches(masks[:split], batch_size)
    for batch in ev.length_matched_batches(masks[split:], batch_size):
        batches.append([split+i for i in batch])
    return batches


@torch.inference_mode()
def run(family, seed, target, changed_only=False, draw=SEED, *, root=ROOT, out=OUT, model=None, matched=False, extra=False, diagnostic=False, batch_size=4, require_baseline=True, profile_evaluator=None, evaluation_rows=None, batch_split=None):
    suffix = "" if draw == SEED else f"-draw-{draw}"
    progress_prefix = "matched" if matched else "changed-position"
    if extra:
        progress_prefix = "controls"
    frozen = study.read(root/"protocol.json")
    rows = corpus(frozen, "original")[:500] if evaluation_rows is None else evaluation_rows
    model = model or study.load_study_model(frozen, family)
    loaded = ev.load_variant(dict(model_id=model, attention_implementation="sdpa", merge_lora=False),
                             study.arm(root/f"{family}-{seed}"/f"dlr{target}"))
    try:
        loaded.model.eval()
        data = loaded.tokenizer([t for _,_,t in rows], truncation=True, max_length=128,
                                padding="max_length", return_tensors="pt")
        batches = scoring_batches(data.attention_mask.tolist(), batch_size, batch_split)
        def forward(batch, transform=None):
            ids = data.input_ids[batch].cuda()
            mask = data.attention_mask[batch].cuda()
            out, gates = ev.routed_forward(torch, loaded, ids, mask, gate_transform=transform)
            labels = ids[:,1:].masked_fill(mask[:,1:]==0,-100)
            loss = F.cross_entropy(out.logits[:,:-1].float().transpose(1,2), labels, reduction="none")
            return gates.bool().numpy(), loss.sum(1).cpu().numpy(), loss.cpu().numpy()
        bank = None
        capture = getattr(profile_evaluator, "capture", None)
        if capture:
            handle = loaded.router.register_forward_pre_hook(capture)
        losses = np.zeros(len(rows))
        native_tokens = np.zeros((len(rows), data.input_ids.shape[1]-1))
        for index, batch in enumerate(batches, 1):
            gates, losses_batch, native_tokens[batch] = forward(batch)
            if batch_size == 1 and index % 100 == 0:
                print(f"Native routes: {index}/{len(batches)}", flush=True)
            if bank is None:
                bank = np.empty((len(rows), *gates.shape[1:]), dtype=bool)
            bank[batch] = gates
            losses[batch] = losses_batch
        if capture:
            handle.remove()
        ids = data.input_ids.numpy()
        mask = data.attention_mask.numpy().astype(bool)
        scoreable = np.zeros_like(mask)
        scoreable[:,:-1] = mask[:,:-1] & mask[:,1:]
        valid = scoreable & ~np.isin(ids, loaded.tokenizer.all_special_ids)
        if profile_evaluator is not None:
            n = scoreable.sum(1)
            if evaluation_rows is None:
                reference = study.read(root/f"{family}-{seed}"/f"native{target}.json")["ppl"]["examples"]
                assert n.tolist() == [r[1] for r in reference]
            return profile_evaluator(f"{family}-{seed}-{target}", ids, valid, bank,
                                     native_tokens, batches, forward, rows, n, out)
        if extra:
            from .tmlr_review_controls_extra import shuffled, lookup
            eligible = mask.copy()
            valid = mask
            eligible[:, mask.sum(0)<2] = False
            arms = {}
            for seed_draw in study.DRAWS:
                arms[f"vector_{seed_draw}"] = shuffled(bank, mask, seed_draw, False)
                arms[f"layer_{seed_draw}"] = shuffled(bank, mask, seed_draw, True)
            arms["lookup"], known = lookup(loaded, frozen, ids, mask, bank, ev, torch, batch_size=batch_size)
        else:
            eligible, arms = interventions(ids, valid, bank, draw)
        if matched:
            rng = np.random.default_rng(draw)
            same = arms["same_id"]
            other = bank.copy()
            distance = (same != bank).sum(2)
            for pos in range(ids.shape[1]):
                pool = np.flatnonzero(eligible[:,pos])
                for row in pool:
                    d = distance[row,pos]
                    eligible[row,pos] = False
                    if not d:
                        continue
                    candidates = pool[(ids[pool,pos] != ids[row,pos]) &
                                      ((bank[pool,pos] != bank[row,pos]).sum(1) == d)]
                    if candidates.size:
                        eligible[row,pos] = True
                        other[row,pos] = bank[rng.choice(candidates),pos]
            same[~eligible] = bank[~eligible]
            assert np.array_equal((same != bank).sum(2),(other != bank).sum(2))
            assert np.array_equal(eligible,(other != bank).any(2))
            arms = {"same_id":same, "different_id":other}
        n = scoreable.sum(1)
        assert eligible.any()
        reference = study.read(root/f"{family}-{seed}"/f"native{target}.json")["ppl"]["examples"]
        assert n.tolist()==[r[1] for r in reference]
        records = [dict(row=i, article=a, tokens=int(n[j]), eligible=int(eligible[j].sum()),
                        native_nll_sum=float(losses[j])) for j,(i,a,_) in enumerate(rows)]
        summary = {}
        _, group = np.unique([r["article"] for r in records],return_inverse=True)
        weights = np.bincount(group,weights=n)
        bootstrap = np.random.default_rng(SEED).integers(len(weights),size=(10000,len(weights)))
        def contrast(delta):
            sums = np.bincount(group,weights=delta)
            ci = np.quantile(sums[bootstrap].sum(1)/weights[bootstrap].sum(1),[.025,.975])
            return dict(mean=delta.sum()/n.sum(), article_interval=ci.tolist())
        arm_losses = {}
        for name,routes in arms.items():
            values = np.zeros_like(losses)
            distances = (routes != bank).sum(2)
            if diagnostic:
                changes = routes != bank
                position_loss = np.zeros_like(native_tokens)
            # Keep verified CPU results so a fresh process can resume after a CUDA fault.
            progress = out/f"{progress_prefix}-{family}-{seed}-{target}-{name}{suffix}.progress.json"
            saved = study.read(progress) if changed_only and progress.exists() else {}
            if batch_size == 1:
                print(f"{name}: {len(saved)}/{len(rows)} passages cached", flush=True)
            for batch in batches:
                if changed_only and all(str(j) in saved for j in batch):
                    for j in batch:
                        values[j], cached_excess = saved[str(j)]
                        if not extra:
                            records[j][name+"_changed_excess"] = cached_excess
                    continue
                def swap(gates, attention):
                    assert np.array_equal(gates.bool().cpu().numpy(),bank[batch])
                    return torch.as_tensor(routes[batch],device=gates.device,dtype=gates.dtype)
                _, values[batch], token_loss = forward(batch, swap)
                if diagnostic:
                    position_loss[batch] = token_loss - native_tokens[batch]
                if changed_only:
                    changed = distances[batch,:-1]>0
                    excess = ((token_loss-native_tokens[batch])*changed).sum(1)
                    for j,value in zip(batch,excess):
                        if not extra:
                            records[j][name+"_changed_excess"] = float(value)
                        saved[str(j)] = [float(values[j]),float(value)]
                    study.save(progress,saved)
                    if batch_size == 1 and len(saved) % 100 == 0:
                        print(f"{name}: {len(saved)}/{len(rows)}", flush=True)
            for j,rec in enumerate(records):
                rec[name] = dict(nll_sum=float(values[j]), changed=int((distances[j]>0).sum()),
                                 flipped_bits=int(distances[j].sum()))
            if diagnostic:
                x = distances[:, :-1][eligible[:, :-1]]
                y = position_loss[eligible[:, :-1]]
                counts = np.bincount(x)
                layer_counts = changes.sum(axis=(0, 1))
                assert counts.sum() == eligible.sum() and layer_counts.sum() == x.sum()
                out.mkdir(exist_ok=True, parents=True)
                study.save(out/f"position-{family}-{seed}-{target}-{draw}-{name}.json",
                           dict(counts=counts.tolist(), excess_sums=np.bincount(x, weights=y).tolist(),
                                layer_counts=layer_counts.tolist(), slope=float(np.polyfit(x, y, 1)[0])))
            arm_losses[name] = values
            summary[name] = dict(**contrast(values-losses), changed_fraction=(distances>0).sum()/eligible.sum(),
                                 mean_hamming=distances.sum()/eligible.sum())
        for control in arms:
            if not extra and control != "same_id":
                summary["same_minus_"+control] = contrast(arm_losses["same_id"]-arm_losses[control])
        result = dict(family=family,training_seed=seed,target=target,draw=draw,eligible=int(eligible.sum()),
                      eligible_fraction=eligible.sum()/valid.sum(),ordinary_scoreable=int(valid.sum()),
                      scored_tokens=int(n.sum()),summary=summary,rows=records)
        out.mkdir(exist_ok=True,parents=True)
        path = out/f"same-token-pilot-{family}-{seed}-{target}{suffix}.json"
        if extra:
            path = out/f"controls-{family}-{seed}-{target}.json"
            result["lookup_known"] = known
            result["valid_inputs"] = int(mask.sum())
            result.pop("draw")
            for name, routes in arms.items():
                summary[name]["changed_fraction"] = sum(r[name]["changed"] for r in records)/mask.sum()
                summary[name]["mean_hamming"] = sum(r[name]["flipped_bits"] for r in records)/mask.sum()
                summary[name]["active_fraction"] = float(routes[mask].mean())
            result["native_active_fraction"] = float(bank[mask].mean())
            differences = [arm_losses[f"layer_{d}"]-arm_losses[f"vector_{d}"] for d in study.DRAWS]
            summary["layer_minus_vector"] = contrast(np.mean(differences,axis=0))
        elif matched:
            path = out/f"matched-{family}-{seed}-{target}-{draw}.json"
        elif changed_only:
            original = study.read(path) if path.exists() or (require_baseline and draw == SEED) else None
            if original is not None:
                for rec,old in zip(records,original["rows"],strict=True):
                    for key in old:
                        assert rec[key]==old[key], (rec["row"],key)
            for name in arms:
                total = sum(r[name]["changed"] for r in records)
                assert total>0
                summary[name]["excess_per_changed_position"] = sum(r[name+"_changed_excess"] for r in records)/total
            path = out/f"changed-position-{family}-{seed}-{target}{suffix}.json"
        study.save(path,result)
        if changed_only:
            for name in arms:
                (out/f"{progress_prefix}-{family}-{seed}-{target}-{name}{suffix}.progress.json").unlink(missing_ok=True)
        print(path, json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2))
    finally:
        ev.cleanup_loaded(loaded)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check",action="store_true")
    parser.add_argument("--family",choices=study.MODELS,default="tiny")
    parser.add_argument("--seed",type=int,choices=study.SEEDS,default=42)
    parser.add_argument("--target",type=int,choices=study.TARGETS,default=30)
    parser.add_argument("--changed-only",action="store_true")
    parser.add_argument("--draw",type=int,default=SEED)
    parser.add_argument("--matched-diagnostic",action="store_true")
    parser.add_argument("--matched-all",action="store_true")
    parser.add_argument("--extra-controls",action="store_true")
    args=parser.parse_args()
    self_check()
    if args.self_check:
        print("CPU donor and bit-flip checks passed")
    else:
        os.environ.setdefault("HF_HUB_OFFLINE","1")
        with sdpa_kernel(SDPBackend.MATH):
            if args.matched_diagnostic:
                run(args.family,args.seed,args.target,draw=args.draw,out=OUT.parent/"tmlr-position",matched=True,diagnostic=True)
            elif args.extra_controls:
                dest = OUT.parent/"tmlr-extra-controls"
                for family in study.MODELS:
                    for seed in study.SEEDS:
                        for target in study.TARGETS:
                            if not (dest/f"controls-{family}-{seed}-{target}.json").exists():
                                run(family,seed,target,out=dest,extra=True)
            elif args.matched_all:
                dest = OUT.parent/"tmlr-distance"
                for family in study.MODELS:
                    for seed in study.SEEDS:
                        for target in study.TARGETS:
                            for draw in range(SEED,SEED+3):
                                if not (dest/f"matched-{family}-{seed}-{target}-{draw}.json").exists():
                                    run(family,seed,target,draw=draw,out=dest,matched=True)
            else:
                run(args.family,args.seed,args.target,args.changed_only,args.draw)

