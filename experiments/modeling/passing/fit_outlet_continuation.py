"""Learn seven seconds of scoring value from observed medium-match states."""
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from math import dist, hypot
import json
import numpy as np

from fit_shooting_lane import archive
from forecast_native_shots import fit, scores
from match_store import load_match, save
from replay_outlet_value import OUT as BASE
from shot_preparation import metres

OUT = BASE/"early-field-value"


def view(state, side):
    sign = 1 if side == 0 else -1
    our, their = ("ours","theirs") if side == 0 else ("theirs","ours")
    bx, by = metres(state["ball"])
    vx, vy = metres(state["ball_direction"])
    x = sign*bx
    owned = state["possession"][0]
    carrier, loose = int(owned==side), int(owned==-1)
    near = max(0, 1-hypot(54.4-x,by)/55)
    attack = [metres(p) for p,on in zip(state[our],state[our+"_active"]) if on]
    defence = [metres(p) for p,on in zip(state[their],state[their+"_active"]) if on]
    ball = (bx,by)
    crowd = min(dist(ball,p) for p in defence)
    control = min(dist(ball,p) for p in attack)
    cover = sum(sign*px>x and abs(py-by)<8 for px,py in defence)
    keeper = metres(state[their][0])
    return [x/54.4,abs(by)/30,near,near**2,carrier,loose,near*carrier,near*loose,
            vx*sign,vy*(1 if by>0 else -1),state["ball"][2],near*vx*sign,control,crowd,
            near*crowd,cover,dist(keeper,(sign*54.4,0)),state["mode"]=="normal",
            state["mode"]=="corner",state["mode"]=="free_kick"]


def extract(path):
    g = load_match(path)
    states = [r["state"] for r in g["decisions"]] + [g["final_state"]]
    assert len(states)==3002
    goals = [i for i in range(1,len(states)) if states[i]["score"]!=states[i-1]["score"]]
    x, y = [], []
    for i in range(g["seed"]%10,len(states)-70,10):
        j = bisect_right(goals,i)
        team = -1
        if j<len(goals) and goals[j]<=i+70:
            team = int(states[goals[j]]["score"][1] > states[i]["score"][1])
        x.append([view(states[i],s) for s in (0,1)])
        y.append([int(team==s) for s in (0,1)])
    return np.asarray(x,dtype=np.float32),np.asarray(y,dtype=np.float32)


def main():
    OUT.mkdir(exist_ok=True)
    files = archive()[::2]
    split = {k:[p for i,p in enumerate(files) if (i%5==0)==(k=="test")] for k in ("train","test")}
    data = {}
    for part, paths in split.items():
        with ProcessPoolExecutor(max_workers=3) as pool:
            result = list(pool.map(extract,paths))
        data[part] = tuple(np.concatenate(values) for values in zip(*result))
    train, held = data["train"],data["test"]
    model, metrics = [],[]
    for side in (0,1):
        x,y=train[0][:,side],train[1][:,side]
        pars=fit(x,y)
        pred=1/(1+np.exp(-scores(held[0][:,side],pars)))
        labels=held[1][:,side]
        metrics.append(dict(n=len(labels),actual=float(labels.mean()),predicted=float(pred.mean()),
                            brier=float(np.mean((pred-labels)**2)),constant=float(np.mean((y.mean()-labels)**2))))
        model.append(pars)
    save(OUT/"continuation.json",dict(models=model,metrics=metrics,training=[p.stem for p in split["train"]],
                                      validation=[p.stem for p in split["test"]]))
    print("seven-second forecast",metrics,flush=True)


if __name__=="__main__":
    main()
