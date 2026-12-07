"""Test whether an interrupted pass will still reach the original passer's boot."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from audit_interrupted_passes import BUTTON, OUT as PARENT
from challenged_kick import challenged
from compare_clean_defenses import frozen_json
from forecast_native_shots import fit, scores
from match_store import load_match, save
from trace_native_concessions import OUT as TOUCHES, source

OUT = PARENT / "contact-forecast"
GROUPS = ("training_early", "training_later", "development", "confirmation", "official", "test_new")


def contacts(rows, touches):
    """Attribute each kick once, to the last matching, uninterrupted pass request."""
    result = {}
    for idx, event in enumerate(touches):
        if event["team"] or not event["shirt"] or event["type"] != "kicked" or event["action"] not in BUTTON:
            continue
        end = event["tick"]
        if end >= len(rows):
            continue
        shirt = event["shirt"]
        for start in range(end, max(-1,end-26), -1):
            row = rows[start]
            state = row["state"]
            if state["active"] != shirt or state["mode"] != "normal" or state["score"] != rows[end]["state"]["score"]:
                break
            if row["reply"] not in ("s","l","p","h"):
                continue
            if (row["reply"] == BUTTON[event["action"]] and state["possession"] == [0,shirt]
                    and start not in result):
                prior = [t for t in reversed(touches[:idx]) if t["tick"] >= start]
                # The intervening touch must be by a rival, not another, completed pass by this shirt.
                if prior and prior[0]["team"] == 1 and not any(t["team"] == 0 and
                        t["shirt"] == shirt and t["action"] in BUTTON and t["type"] == "kicked" for t in prior):
                    result[start] = end
            break
    return result


def extract(job):
    path, native = job
    game = load_match(path)
    rows = game["decisions"]
    kicks = contacts(rows, json.loads(native.read_text())["touches"])
    frames = []
    for i in range(len(rows)):
        q = challenged(rows,i)
        if q:
            start, features = q
            frames.append((features, [game["seed"], start, i, kicks.get(start,-1)]))
    return frames


def dataset(stage):
    dest = OUT / (stage+".npz")
    if not dest.exists():
        jobs = [(p, TOUCHES/stage/p.name) for p in sorted(source(stage).glob("match-*.json"))]
        assert len(jobs) == 20
        with ProcessPoolExecutor(max_workers=3) as pool:
            frames = [row for group in pool.map(extract,jobs) for row in group]
        x, meta = map(np.asarray,zip(*frames))
        np.savez_compressed(dest,x=x,meta=meta)
    with np.load(dest) as data:
        return data["x"], data["meta"]


def timely(meta):
    delta = meta[:,3] - meta[:,2]
    return (delta >= 2) & (delta <= 12)


def warnings(meta, values, threshold):
    selected = {}
    for seed,start,i,kick in meta[values >= threshold].tolist():
        selected.setdefault((seed,start), dict(seed=seed, start=start, tick=i, kick=kick))
    return list(selected.values())


def metrics(meta, values, threshold):
    selected = warnings(meta,values,threshold)
    positive = {tuple(row[:2]) for row in meta[timely(meta)]}
    total = len({tuple(row[:2]) for row in meta})
    right = sum(2 <= e["kick"]-e["tick"] <= 12 for e in selected)
    return dict(requests=total, actionable=len(positive), alerts=len(selected), correct=right,
                precision=right/max(1,len(selected)), recall=right/max(1,len(positive)))


def select(meta, values):
    choices = []
    for cut in np.unique(np.quantile(values,np.linspace(0,1,151))):
        m = metrics(meta,values,cut)
        if m["precision"] >= .4:
            choices.append((m["correct"],m["precision"],float(cut)))
    return max(choices)[2] if choices else float(np.max(values)+1)


def main():
    OUT.mkdir(exist_ok=True)
    groups = {s:[p.name for p in sorted(source(s).glob("match-*.json"))] for s in GROUPS}
    assert len({p for ps in groups.values() for p in ps}) == 120
    frozen_json(OUT/"design.json",dict(groups=groups, method="Include every own-half outfielder pass request followed by rival possession while the passer remains controlled. At each normal-play rival-owned or loose-ball frame within seven metres and up to 25 ticks after the request, estimate whether the original kick will actually make native contact 2 to 12 ticks ahead. Require the same shirt and pass type, no later pass or shot request, an intervening native rival touch and no completed prior pass by that shirt. Train on 60 games and tune on 20. Per request count only the first warning. Tune learned and distance-only rules independently for most timely contacts with at least 40% precision. Test both on two disjoint groups of 20. To advance, require at least 5 correct forecasts in each group and pooled precision and correct count at least as good as distance alone. Assess actual game consequences separately."))
    data = {s:dataset(s) for s in GROUPS}
    x = np.concatenate([data[s][0] for s in GROUPS[:3]])
    y = np.concatenate([timely(data[s][1]) for s in GROUPS[:3]])
    model = fit(x,y)
    tx,tm = data["confirmation"]
    cut = select(tm,scores(tx,model))
    near = select(tm,-tx[:,0])
    report = {}
    for s,(x,meta) in data.items():
        pred = scores(x,model)
        report[s] = dict(forecast=metrics(meta,pred,cut),distance=metrics(meta,-x[:,0],near))
        save(OUT/(s+"-warnings.json"),warnings(meta,pred,cut))
    hold = [report[s] for s in GROUPS[-2:]]
    hits, alerts = ({k:sum(r[k][field] for r in hold) for k in ("forecast","distance")} for field in ("correct","alerts"))
    passed = (all(r["forecast"]["correct"] >= 5 for r in hold) and hits["forecast"] >= hits["distance"]
              and hits["forecast"]*alerts["distance"] >= hits["distance"]*alerts["forecast"])
    save(OUT/"model.json",dict(**model,threshold=cut))
    save(OUT/"validation.json",dict(passed=passed, distance_cutoff=-near, groups=report))
    for s in GROUPS:
        print(s, report[s], flush=True)


if __name__ == "__main__":
    main()
