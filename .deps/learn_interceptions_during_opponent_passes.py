"""Fit a completion confidence on separate matches and score it on every held-out forecast."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from compare_clean_defenses import frozen_json
from evaluate_incoming_receiver_switch import OUT as STUDY, PARENT
from hard_evals import check, read, signature, verified_game
from incoming_receiver_switch import incoming, offer
from match_store import save
from receiver_interception_risk import estimate, inputs


OUT = STUDY / "interception-risk"


def examples(args):
    phase, p = args
    seed = int(p.stem[6:])
    dest = OUT/phase/p.name
    if dest.is_file():
        return read(dest)
    game = verified_game(p.parent,seed)
    rows = game["decisions"]
    data = []
    for t in range(1, len(rows)-80):
        s = rows[t]["state"]
        pred = incoming(rows[t-1]["state"], s, game["features"]["defend_wide_delivery"])
        if pred is None:
            continue
        actual = None
        for row in rows[t+1:t+31]:
            z = row["state"]
            if z["score"] != s["score"] or z["mode"] != "normal":
                break
            side, player = z["possession"]
            if side >= 0:
                actual = side*11 + player
                break
        data.append(dict(seed=seed, tick=t, x=inputs(s,pred), correct=actual==pred["index"],
                         actual=actual, offered=bool(offer(s,rows[t]["reply"],pred)), base=pred["probability"]))
    save(dest, data)
    return data


def fit(rows):
    x = np.array([r["x"] for r in rows])
    y = np.array([r["correct"] for r in rows])
    mean = x.mean(axis=0)
    scale = x.std(axis=0).clip(.05)
    a = np.column_stack((np.ones(len(x)), ((x-mean)/scale).clip(-4,4)))
    w = np.zeros(a.shape[1])
    penalty = np.diag([0.] + [6.]*(a.shape[1]-1))
    for _ in range(30):
        p = 1/(1+np.exp(-(a@w).clip(-35,35)))
        step = np.linalg.solve(a.T@((p*(1-p))[:,None]*a) + penalty, a.T@(y-p) - penalty@w)
        w += step
        if max(abs(step)) < 1e-7:
            break
    return dict(mean=mean.tolist(), scale=scale.tolist(), weights=w[1:].tolist(), intercept=float(w[0]))


def metrics(rows, model, threshold):
    preds = [estimate(r["x"],model) for r in rows]
    y = [r["correct"] for r in rows]
    high = [r for r, p in zip(rows,preds) if p>=threshold]
    original = sorted(rows,key=lambda r:-r["base"])[:len(high)]
    return dict(cases=len(rows), correct=sum(y), our_interception=sum(r["actual"] is not None and r["actual"]<11 for r in rows),
                selected=len(high), selected_correct=sum(r["correct"] for r in high),
                confidence_only_same_count=sum(r["correct"] for r in original),
                base_brier=float(np.mean([(r["base"]-r["correct"])**2 for r in rows])),
                model_brier=float(np.mean([(p-v)**2 for p,v in zip(preds,y)])))


def main():
    OUT.mkdir(exist_ok=True)
    source = read(PARENT/"learned-goalward-exits/design.json")["fixtures"]
    splits = {"train":source["train"][:80], "tune":source["train"][80:], "held":source["held"]}
    splits["public"] = [str(PARENT/f"screen-{i}/current"/f"match-{s}.json") for i,b in
                        enumerate(read(PARENT/"design.json")["screen"],1) for s in b]
    check(len({Path(p).stem for group in splits.values() for p in group})==200,"Expected disjoint match seeds")
    frozen_json(OUT/"design.json",dict(fixtures=splits, feature_sha256=signature(Path(__file__).resolve().parents[1]/"receiver_interception_risk.py"),
        method="Fit a ridge logistic estimate of the named rival receiving in three seconds on 80 games. "
        "Use keeper and outfielder distances along the flight. Select the highest-precision cut retaining at "
        "least half of offered situations on 20 tuning games. Freeze it. On public and 60 held games, require "
        "lower Brier error on offered situations, at least half of them retained, and at least as many correct "
        "names as the original confidence ranking at identical coverage. Test actual buttons separately."))
    report = {}
    model = None
    for phase, files in splits.items():
        (OUT/phase).mkdir(exist_ok=True)
        with ProcessPoolExecutor(3) as pool:
            rows = [r for batch in pool.map(examples,[(phase,Path(f)) for f in files]) for r in batch]
        offered = [r for r in rows if r["offered"]]
        if phase=="train":
            model=fit(rows)
        if phase=="tune":
            scores={c:metrics(offered,model,c) for c in (.0,.45,.50,.55,.60,.65,.70,.75,.80,.85)}
            eligible=[c for c,s in scores.items() if s["selected"]>=max(1,len(offered)/2)]
            model["cut"]=max(eligible,key=lambda c:(scores[c]["selected_correct"]/scores[c]["selected"],
                                                    scores[c]["selected"]))
            frozen_json(OUT/"model.json",model)
        report[phase] = {k:metrics(v,model,model.get("cut",0)) for k,v in (("all",rows),("offered",offered))}
        save(OUT/"results.json",report)
        print(phase,report[phase]["offered"],flush=True)
    qualified = all((q:=report[phase]["offered"])["model_brier"] < q["base_brier"] and
                    q["selected"]>=q["cases"]/2 and q["selected_correct"]>=q["confidence_only_same_count"]
                    for phase in ("held","public"))
    save(OUT/"decision.json",dict(advance=qualified,threshold=model["cut"]))


if __name__ == "__main__":
    main()
