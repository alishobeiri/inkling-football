"""Learn and validate one-second first-touch action advantages using all eight native directions."""
from concurrent.futures import ProcessPoolExecutor
import json
from random import Random
import sys

import numpy as np
from compare_clean_defenses import frozen_json
from compare_regain_first_headings import OUT as PRIOR
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from first_touch_value import predictors
from match_store import load_match,save
from regain_first_heading import arriving,exits
from replay_outlet_afterstates import files
from short_pass_projection import UNIT

OUT=PRIOR/"learned-heading"
STAGES={"train":("training_early","training_later","development"),"validation":("confirmation",),"test":("test_new",)}
KEYS=list(UNIT)
PENALTIES=(10,50,250,1000)
THRESHOLDS=(0.,.3,.7,1.5)


def starts(g):
    rows=g["decisions"];candidates=[];last=-40
    for i,r in enumerate(rows[:-20]):
        if i-last>=40 and r["reply"] in UNIT and arriving(rows,i):
            candidates.append(i);last=i
    return set(Random(g["seed"]+80133).sample(candidates,min(5,len(candidates))))


def replay(job):
    split,path=job
    from football_loop import state
    dest=OUT/split/path.name.replace("match-","seed-")
    if dest.is_file():return json.loads(dest.read_text())
    g=load_match(path);fs=g["features"];indices=starts(g);records=[]
    with simulator_slot():
        env,keys,ids=setup(g,path)
        try:
            raw=env.reset()[0]
            for i,r in enumerate(g["decisions"][:max(indices,default=-1)+1]):
                if i in indices:
                    s=state(raw,12,fs);assert s==r["state"]
                    snap=env.get_state();escape,outlet,_,_=exits(s);arms=[]
                    for key in KEYS:
                        env.set_state(snap);owners=[];events=[]
                        for t in range(10):
                            # The directional input sticks until superseded in GRF.
                            native,_,done,_=env.step(ids[keys[key if t==0 else "5"]])
                            assert not done
                            obs=native[0];owners.append(int(obs["ball_owned_team"]))
                            events.append([int(k) for k in obs["score"]])
                        arms.append(dict(key=key,owners=owners,gf=events[-1][0]-s["score"][0],ga=events[-1][1]-s["score"][1],
                                         x=predictors(s,key),check=state_hash(state(obs,12,fs))))
                    records.append(dict(seed=g["seed"],tick=i,base=r["reply"],escape=escape or r["reply"],
                                        outlet=outlet or escape or r["reply"],arms=arms))
                    env.set_state(snap)
                raw=env.step(ids[r["action"]])[0][0]
        finally:env.close()
    save(dest,records);return records


def matrices(rows):
    x=np.asarray([[a["x"] for a in r["arms"]] for r in rows])
    us=np.asarray([[a["owners"].count(0) for a in r["arms"]] for r in rows])
    them=np.asarray([[a["owners"].count(1) for a in r["arms"]] for r in rows])
    return x,us,them


def evaluate(rows,w,c):
    x,us,them=matrices(rows);pred=x@w
    here=np.arange(len(rows));base=np.array([KEYS.index(r["base"]) for r in rows]);top=pred.argmax(axis=1)
    pick=np.where(pred[here,top]-pred[here,base]>c,top,base)
    results={};values={}
    for name,idx in [('normal',base),('space',[KEYS.index(r['escape']) for r in rows]),('outlet',[KEYS.index(r['outlet']) for r in rows]),('learned',pick)]:
        a=us[here,idx];b=them[here,idx];values[name]=a-b
        results[name]=dict(cases=len(rows),own=int(a.sum()),opposing=int(b.sum()),net=int((a-b).sum()),changed=int(np.sum(idx!=base)))
    diff=values["learned"]-values["normal"]
    groups={}
    for row,d in zip(rows,diff):groups.setdefault(row["seed"],[]).append(d)
    sums=np.array([[sum(v),len(v)] for v in groups.values()])
    bootstrap=np.random.default_rng(42209).integers(0,len(sums),(5000,len(sums)))
    draw=sums[bootstrap].sum(axis=1)
    return results, np.quantile(draw[:,0]/draw[:,1],[.025,.975]).tolist()


def main():
    OUT.mkdir(exist_ok=True)
    paths={k:[p for group in v for p in files(group)] for k,v in STAGES.items()}
    assert len({p.stem for ps in paths.values() for p in ps})==sum(map(len,paths.values()))==100
    frozen_json(OUT/"design.json",dict(splits={k:[p.stem for p in ps] for k,ps in paths.items()},method=
        "Use up to five uniformly sampled and separated eligible challenges per match, sampled without goal or touch labels. Restore each state for every legal movement direction. Press the direction once then idle nine native ticks, with normal sticky movement. Label team-controlled minus opponent-controlled ticks over one second. Fit ridge regression on within-state differences across directions in 60 games. On 20 other games choose shrinkage and minimum predicted benefit over the ordinary direction. Freeze before evaluating the remaining 20 games. Count possession for both teams and report a match-cluster bootstrap interval; a new full-match test requires more net ticks, no fewer own ticks, no extra opposing ticks, and a positive lower interval over ordinary play.", penalties=PENALTIES,thresholds=THRESHOLDS))
    data={}
    for split,ps in paths.items():
        (OUT/split).mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=3) as pool:
            data[split]=[r for items in pool.map(replay,[(split,p) for p in ps]) for r in items]
        print(split,len(data[split]),flush=True)
        if split=="validation":
            x,us,them=matrices(data["train"]);x=x-x.mean(axis=1,keepdims=True)
            x=x.reshape(-1,x.shape[-1]);scale=x.std(axis=0).clip(.05);x=x/scale
            y=us-them;y=(y-y.mean(axis=1,keepdims=True)).ravel()
            best=None
            for pen in PENALTIES:
                w=np.linalg.solve(x.T@x+pen*np.eye(x.shape[1]),x.T@y)/scale
                for cutoff in THRESHOLDS:
                    scores,_=evaluate(data[split],w,cutoff)
                    rank=(scores["learned"]["net"],-scores["learned"]["opposing"],pen,cutoff)
                    if best is None or rank>best[0]:best=rank,dict(weights=w.tolist(),threshold=cutoff,penalty=pen)
            model=best[1];frozen_json(OUT/"model.json",model)
    scores,interval=evaluate(data["test"],np.array(model["weights"]),model["threshold"])
    a,b=scores["learned"],scores["normal"];passed=a["net"]>b["net"] and a["own"]>=b["own"] and a["opposing"]<=b["opposing"] and interval[0]>0
    save(OUT/"held-out.json",dict(scores=scores,cluster_interval=interval,passed=bool(passed)))
    print(scores,interval,passed,flush=True)

def verify_heldout(path):
    from football_loop import state
    g = load_match(path)
    records = json.loads((OUT / "test" / path.name.replace("match-", "seed-")).read_text())
    by_tick = {r["tick"]: r for r in records}
    assert set(by_tick) == starts(g)
    checked = 0
    with simulator_slot():
        env, keys, ids = setup(g, path)
        try:
            raw = env.reset()[0]
            for i, row in enumerate(g["decisions"][:max(by_tick, default=-1)+1]):
                if i in by_tick:
                    initial = state(raw, 12, g["features"])
                    assert initial == row["state"]
                    snap = env.get_state()
                    for arm in by_tick[i]["arms"]:
                        env.set_state(snap)
                        owners = []
                        for key in (arm["key"], *("5" for _ in range(9))):
                            obs = env.step(ids[keys[key]])[0][0]
                            owners.append(int(obs["ball_owned_team"]))
                        end = state(obs, 12, g["features"])
                        assert owners == arm["owners"] and state_hash(end) == arm["check"]
                        assert [end["score"][j]-initial["score"][j] for j in (0,1)] == [arm["gf"],arm["ga"]]
                        checked += 1
                    env.set_state(snap)
                raw = env.step(ids[row["action"]])[0][0]
        finally:
            env.close()
    return dict(seed=g["seed"], positions=len(records), directions=checked)


if __name__=="__main__":
    if sys.argv[1:2] == ["verify"]:
        with ProcessPoolExecutor(max_workers=2) as pool:
            records = list(pool.map(verify_heldout, files("test_new")))
        save(OUT/"verified-test.json", records)
        print("Verified directions", sum(r["directions"] for r in records), flush=True)
    else:
        main()
