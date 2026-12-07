"""Validate the likely receiver and the chance of a completion independently for all three passes."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np

from audit_pass_targets import receiving_shirt
from fit_pass_counter_risk import OUT as PROJECT, ROOT, archive, fixtures
from match_store import load_match, save
from opponent_receiver import probabilities
from pass_counter_risk import POWER, ready
from pass_destination import NO_COMPLETION, features

OUT = PROJECT/"destination"
BUTTONS = tuple(POWER)


def sample(path):
    game = load_match(path)
    rows = game["decisions"] + [dict(state=game["final_state"])]
    observations = []
    for i, r in enumerate(rows[:-140]):
        key = r["reply"]
        if key not in POWER or not ready(rows, i):
            continue
        actual = receiving_shirt(rows, i)
        label = NO_COMPLETION if actual is None else actual
        x, available, nominal = features(rows, i, key)
        assert available[label]
        observations.append((x, available, label, nominal, BUTTONS.index(key)))
    return observations


def describe(data, model, priors):
    x, available, actual, nominal, key = data
    p = probabilities(x, available, model)
    teammates = p[:, :NO_COMPLETION]
    top = teammates.argmax(axis=1)
    chance = teammates.max(axis=1)
    received = actual != NO_COMPLETION
    report = {}
    for n, button in enumerate(BUTTONS):
        mask = key == n
        done = mask & received
        # The 50% threshold refers to the joint event of a completed pass to this shirt.
        named = mask & (chance >= .5)
        report[button] = dict(attempts=int(mask.sum()), received=int(done.sum()),
            correct=int((done & (top == actual)).sum()), nominal=int((done & (nominal == actual)).sum()),
            named=int(named.sum()), correct_when_named=int((named & (top == actual)).sum()),
            changed=int((done & (top != nominal)).sum()),
            completion_brier=float(np.mean((teammates[mask].sum(axis=1) - received[mask])**2)),
            prior_brier=float(np.mean((priors[n] - received[mask])**2)))
    return report


def main():
    import torch
    from torch import nn
    torch.manual_seed(21835)
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    candidates = archive()
    groups = dict(train=[p for k,p in enumerate(candidates) if k%6], tune=candidates[::6], test=fixtures())
    assert len({p.name for paths in groups.values() for p in paths}) == sum(map(len,groups.values()))
    save(OUT/"design.json", dict(groups={k:[p.name for p in paths] for k,paths in groups.items()},
         target="First other teammate to control the ball within 4 seconds before an opponent or restart; "
                "otherwise no completion. Only use positions and history visible at button time. "
                "Evaluate top-shirt accuracy on completions and also the unconditional proportion of correct "
                "named shirts when predicted probability is at least 50%. Require higher top-shirt accuracy "
                "and lower completion Brier than the corresponding controls for each pass type."))
    data = {}
    for name, paths in groups.items():
        with ProcessPoolExecutor(max_workers=4) as pool:
            rows = [r for batch in pool.map(sample, paths) for r in batch]
        data[name] = tuple(np.stack(col) for col in zip(*rows))
        del rows
        print(name, len(paths), len(data[name][0]), flush=True)
    xt, mt, yt, _, kt = data["train"]
    mean = xt[mt].mean(axis=0)
    scale = xt[mt].std(axis=0).clip(.05)
    def batch(name):
        x, mask, y, *_ = data[name]
        return torch.from_numpy(((x-mean)/scale).clip(-8,8)), torch.from_numpy(mask), torch.from_numpy(y)
    x, mask, y = batch("train")
    xv, mv, yv = batch("tune")
    net = nn.Sequential(nn.Linear(x.shape[-1],64), nn.ReLU(), nn.Linear(64,32), nn.ReLU(), nn.Linear(32,1))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0015)
    best = float("inf")
    path = OUT/"pass-destination.npz"
    for epoch in range(24):
        for idx in torch.randperm(len(x)).split(256):
            scores = net(x[idx]).squeeze(-1).masked_fill(~mask[idx], -1e5)
            loss = nn.functional.cross_entropy(scores,y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            logits = net(xv).squeeze(-1).masked_fill(~mv, -1e5)
            val = nn.functional.cross_entropy(logits,yv).item()
            if val < best:
                best = val
                params = dict(mean=mean,scale=scale)
                for j, layer in enumerate(net[::2]):
                    params[f"w{j}"] = layer.weight.numpy().T.copy()
                    params[f"b{j}"] = layer.bias.numpy().copy()
                assert np.allclose(probabilities(data["tune"][0][:32],data["tune"][1][:32],params),
                                   logits[:32].softmax(-1).numpy(), atol=1e-4)
                np.savez_compressed(path, **params)
    priors = [np.mean(yt[kt==k] != NO_COMPLETION) for k in range(len(BUTTONS))]
    with np.load(path, allow_pickle=False) as model:
        report = describe(data["test"], model, priors)
    usable = all(r["correct"]>r["nominal"] and r["completion_brier"]<r["prior_brier"] for r in report.values())
    save(OUT/"validation.json",dict(usable=usable, by_button=report,
         config=dict(path=str(path.relative_to(ROOT)),sha256=sha256(path.read_bytes()).hexdigest())))
    print("reserved matches", report, flush=True)


if __name__ == "__main__":
    main()
