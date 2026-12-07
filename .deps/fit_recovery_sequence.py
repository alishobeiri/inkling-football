"""Fit next-button preferences from contiguous, expert-played recovery sequences."""
from hashlib import sha256
import json

import numpy as np

from demonstration_scout import weights
from inspect_reference_regains import OUT as REFERENCE, ROOT
from match_store import save
from player_context import ACTION_KEYS
from recovery_sequence import inputs, preference
from test_central_regain import BASE

OUT = REFERENCE/"sequence-ranking"


def data(stage):
    f = json.loads((BASE/"features.json").read_text())["demonstration_scout"]
    scout = weights(f["path"], f["sha256"])
    samples = []
    for p in sorted((REFERENCE/"sequences"/stage).glob("seed-*.json")):
        g = json.loads(p.read_text())
        original = json.loads((REFERENCE/"through-reception"/stage/p.name).read_text())
        expected = {r["tick"]:r["outcomes"]["receiver"]["reference_steps"] for r in original["records"]}
        assert expected == {r["tick"]:len(r["moves"]) for r in g["records"]}
        for r in g["records"]:
            rows = r["prior"] + r["moves"]
            start = len(r["prior"])
            for i in range(start, len(rows)):
                x, prior = inputs(rows, i, start, scout)
                samples.append((x, prior, ACTION_KEYS.index(rows[i]["reply"]), g["seed"]))
    return [np.stack(t) for t in zip(*samples)]


def fit(data, epochs):
    import torch
    x, prior, y, _ = data
    torch.manual_seed(42)
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .15)
    a = torch.from_numpy(((x-mean)/scale).clip(-5, 5))
    b, labels = torch.from_numpy(prior), torch.from_numpy(y)
    model = torch.nn.Sequential(torch.nn.Linear(a.shape[1], 48), torch.nn.ReLU(),
                                torch.nn.Dropout(.15), torch.nn.Linear(48, len(ACTION_KEYS)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.03)
    for _ in range(epochs):
        for js in torch.randperm(len(y)).split(80):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(a[js])+.5*b[js], labels[js], label_smoothing=.025)
            loss.backward()
            optimizer.step()
    return dict(mean=mean, scale=scale, w0=model[0].weight.detach().numpy().T,
                b0=model[0].bias.detach().numpy(), w1=model[3].weight.detach().numpy().T,
                b1=model[3].bias.detach().numpy())


def metrics(a, y):
    rank = np.argsort(-a, axis=1)
    logp = a - np.logaddexp.reduce(a, axis=1)[:,None]
    return dict(steps=len(y), correct=int((rank[:,0]==y).sum()),
                in_two=int((rank[:,:2]==y[:,None]).any(axis=1).sum()),
                nll=float(-logp[np.arange(len(y)), y].mean()))


if __name__=="__main__":
    import torch
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    save(OUT/"design.json", dict(method="Choose training duration on four whole games isolated from "
         "the other twelve development fixtures. Refit on those sixteen games, freeze, then evaluate "
         "on forty other games. Inputs include only observations and actual past buttons. Advance if "
         "both top-one and top-two accuracy rise and log loss falls. Full-game outcomes decide promotion."))
    dev = data("development")
    valid = dev[3] % 4 == 0
    assert len(set(dev[3][valid]))==4 and len(set(dev[3][~valid]))==12
    folds = {}
    for epochs in (8, 16, 28):
        params = fit([v[~valid] for v in dev], epochs)
        folds[epochs] = metrics(preference(dev[0][valid],dev[1][valid],params),dev[2][valid])
    epochs = min(folds, key=lambda k:folds[k]["nll"])
    params = fit(dev,epochs)
    dest = OUT/"preferences.npz"
    np.savez_compressed(dest,**params)
    assert len(list((REFERENCE/"sequences/confirmation").glob("seed-*.json")))==40
    tx, prior, y, groups = data("confirmation")
    assert len(set(groups))==40 and not set(dev[3]) & set(groups)
    a,b = metrics(preference(tx,prior,params),y),metrics(prior,y)
    usable = a["correct"]>b["correct"] and a["in_two"]>b["in_two"] and a["nll"]<b["nll"]
    save(OUT/"validation.json",dict(epochs=epochs,development=folds,confirmation=a,usual=b,usable=usable,
         path=str(dest.relative_to(ROOT)),sha256=sha256(dest.read_bytes()).hexdigest()))
    print(epochs,a,b,usable,flush=True)
