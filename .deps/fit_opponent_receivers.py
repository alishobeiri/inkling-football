"""Learn where an opponent's next completed pass will go before the ball has left the passer."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from match_store import load_match, save
from opponent_receiver import NO_PASS, encode, probabilities

RUN = ROOT / "runs/tinker-imitation"
OUT = RUN / "opponent-pass-forecast"
BASE = RUN / "scout-corrected-goal-search"
SOURCES = [BASE, BASE / "coached-keeper", BASE / "first-touch-wide-clearance",
           RUN / "scout-corrected/all", RUN / "scout-corrected/coached-keeper"]
TRAIN, TUNE, TEST = list(range(42, 62)), list(range(62, 70)), list(range(1701, 1721))
HORIZON = 28


def collect(seed):
    output = OUT / f"seed-{seed}.npz"
    if output.is_file():
        return
    xs, masks, labels, delays = [], [], [], []
    seen = set()
    for folder in SOURCES:
        path = folder / f"match-{seed}.json"
        if not path.is_file():
            continue
        g = load_match(path)
        if len(g["decisions"]) != g["frames"]:
            continue
        assert g["finished"] and g["frames"] == 3001
        rows = g["decisions"]
        for i in range(0, len(rows)-HORIZON, 4):
            s = rows[i]["state"]
            side, owner = s["possession"]
            if s["mode"] != "normal" or side != 1 or owner == 0 or s["ball"][0] > .35:
                continue
            label, delay = NO_PASS, 0
            for t in range(1, HORIZON+1):
                after = rows[i+t]["state"]
                if after["mode"] != "normal" or after["score"] != s["score"] or after["possession"][0] == 0:
                    break
                if after["possession"][0] == 1 and after["possession"][1] != owner:
                    label, delay = after["possession"][1], t
                    break
            x, mask = encode(s)
            identity = (i, x.tobytes(), mask.tobytes(), label, delay)
            if identity in seen:
                continue
            seen.add(identity)
            assert mask[label]
            xs.append(x); masks.append(mask); labels.append(label); delays.append(delay)
    pending = output.with_suffix(".pending.npz")
    np.savez_compressed(pending, x=np.stack(xs), mask=np.stack(masks),
                        label=np.asarray(labels), delay=np.asarray(delays))
    pending.replace(output)


def load(seeds):
    parts = []
    for seed in seeds:
        with np.load(OUT / f"seed-{seed}.npz") as data:
            parts.append([data[k] for k in ("x", "mask", "label", "delay")])
    return [np.concatenate(column) for column in zip(*parts)]


def fit():
    import torch
    from torch import nn
    torch.manual_seed(5651)
    torch.set_num_threads(3)
    train, tune, test = map(load, (TRAIN, TUNE, TEST))
    x, mask, label, _ = train
    mean = x[mask].mean(0)
    scale = np.maximum(.05, x[mask].std(0))
    def batch(data):
        x, mask, label, _ = data
        return (torch.from_numpy(np.clip((x-mean)/scale, -8, 8)), torch.from_numpy(mask),
                torch.from_numpy(label).long())
    xt, mt, yt = batch(train)
    xv, mv, yv = batch(tune)
    model = nn.Sequential(nn.Linear(x.shape[-1], 72), nn.ReLU(),
                          nn.Linear(72, 48), nn.ReLU(), nn.Linear(48, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=.0012)
    best = float("inf")
    target = OUT / "receivers.npz"
    for epoch in range(24):
        for idx in torch.randperm(len(xt)).split(256):
            logits = model(xt[idx])[..., 0].masked_fill(~mt[idx], -1e5)
            loss = nn.functional.cross_entropy(logits, yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            val = model(xv)[..., 0].masked_fill(~mv, -1e5)
            nll = nn.functional.cross_entropy(val, yv).item()
            if nll < best:
                best = nll
                params = dict(mean=mean, scale=scale)
                for k, layer in enumerate(model[::2]):
                    params[f"w{k}"] = layer.weight.numpy().T.copy()
                    params[f"b{k}"] = layer.bias.numpy().copy()
                assert np.allclose(probabilities(tune[0][:50], tune[1][:50], params),
                                   val[:50].softmax(-1).numpy(), atol=.0001)
                np.savez_compressed(target, **params)
    with np.load(target) as data:
        p = probabilities(test[0], test[1], data)
    x, mask, lab, dt = test
    yes = lab != NO_PASS
    predicted = p[:, :NO_PASS].argmax(-1)
    # Geometry column 16 is distance to the passer. It stays in physical metres.
    closest = np.where(mask[:, :NO_PASS], x[:, :NO_PASS, 16], np.inf).argmin(-1)
    prior = float(np.mean(train[2] != NO_PASS))
    p_completed = 1-p[:, NO_PASS]
    def summarize(subset):
        n = int(subset.sum()); successful = subset & yes
        return dict(positions=n,completed=int(successful.sum()),
                    top_receiver=float(np.mean(predicted[successful]==lab[successful])),
                    nearest_teammate=float(np.mean(closest[successful]==lab[successful])),
                    completion_brier=float(np.mean((p_completed[subset]-yes[subset])**2)),
                    prior_brier=float(np.mean((prior-yes[subset])**2)))
    audit = dict(training=len(xt),tuning=len(xv),test_games=TEST,all=summarize(np.ones(len(lab), bool)),
                 defensive_third=summarize(x[:, 0, 0]<-18),early=summarize(yes & (dt>=12)),
                 confident=summarize(p[:, :NO_PASS].max(-1)>=.30))
    save(OUT / "held-out.json", audit)
    save(OUT / "model.json", dict(path=str(target.relative_to(ROOT)),sha256=sha256(target.read_bytes()).hexdigest()))
    print(json.dumps(audit),flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    save(OUT / "design.json", dict(training=TRAIN,tuning=TUNE,test=TEST,horizon=HORIZON,
         label="First different opponent to receive within 2.8 seconds before loss, restart or goal. All other outcomes count as no completed pass.",
         sources=[str(s.relative_to(ROOT)) for s in SOURCES]))
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(collect, TRAIN+TUNE+TEST))
    fit()
