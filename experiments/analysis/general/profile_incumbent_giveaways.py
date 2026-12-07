"""Measure which own-half giveaways lead to goals with the current, frozen medium player."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from math import dist

import numpy as np
from audit_defensive_choices import scoring_attacks
from audit_last_control import losses
from audit_own_half_losses import OUT
from match_store import load_match,save
from replay_scoring_regains import LATEST
from tactical_context import xy
from test_archived_tactics_together import OUT as LEAGUE
from test_exposed_recovery import OUT as EXPOSED
from test_moving_offside import OUT as OFFSIDE
from test_wing_cutback import OUT as WING


def inspect(path):
    g=load_match(path)
    rows=g["decisions"]+[dict(state=g["final_state"])]
    assert g["finished"] and len(rows)==3002 and g["features"]==json.loads((LATEST/"features.json").read_text())
    attacks,total=scoring_attacks(g)
    assert total==g["score"][1]
    scored={e["tick"] for e in attacks}
    counts={}
    def add(label,goal):
        c=counts.setdefault(label,dict(losses=0,goals=0))
        c["losses"]+=1
        c["goals"]+=goal
    for loss in losses(g):
        q=rows[loss["last_control"]]["state"]
        goal=loss["lost"] in scored
        x,y=xy(q["ball"])
        last=loss["last_control"]
        kick=next((r["reply"] for r in reversed(rows[max(loss["first_control"],last-12):last+1])
                   if r["state"]["active"]==loss["shirt"] and r["reply"] in ("h","l","p","s")),None)
        if x>=0:
            add("opposing half",goal)
            if kick!="s":
                add("non-shot in opposing half",goal)
            continue
        add("own half",goal)
        cover=sum(j not in (0,loss["shirt"]) and on and p[0]<x for j,(on,p) in enumerate(zip(q["ours_active"],q["ours"])))
        if kick!="s":
            add("non-shot in own half with limited cover" if cover<=1 else "non-shot in own half with support",goal)
        add("one or fewer behind" if cover<=1 else "two or more behind",goal)
        deep=dist((x,y),(-1,0))*54.4<=25
        add("within 25m of goal" if deep else "beyond 25m",goal)
        add("within 25m and few behind" if deep and cover<=1 else "remaining own-half losses",goal)
        add("first carrier after regain" if loss["previous"]=="regain" else "other origin",goal)
        add("regain under pressure" if loss["previous"]=="regain" and loss["start_gap"]<=3 else "other sequence",goal)
    return dict(seed=g["seed"],gf=g["score"][0],ga=total,counts=counts)


if __name__=="__main__":
    dirs=[LEAGUE/"development/offside", LEAGUE/"confirmation/offside", LATEST, EXPOSED/"development/regular",
          EXPOSED/"coach-review/development/regular", EXPOSED/"fleeting-control/development/regular",
          WING/"development/regular", OFFSIDE/"development/regular", OFFSIDE/"contact-first/development/regular"]
    paths=[]
    for d in dirs:
        files=sorted(d.glob("match-*.json"))
        assert len(files)==(24 if d==dirs[0] else 40 if d==dirs[1] else 20),d
        assert (d/"sampler-checkpoint.txt").read_bytes()==(LATEST/"sampler-checkpoint.txt").read_bytes()
        assert (d/"player.txt").read_bytes()==(LATEST/"player.txt").read_bytes()
        paths.extend(files)
    assert len({p.stem for p in paths})==len(paths)
    with ProcessPoolExecutor(max_workers=3) as pool:
        games=list(pool.map(inspect,paths))
    total=Counter()
    for game in games:
        total.update(games=1,wins=game["gf"]>game["ga"],clean_wins=game["gf"]>0 and game["ga"]==0,
                     goals_for=game["gf"],goals_against=game["ga"])
    sums={}
    for label in sorted({k for g in games for k in g["counts"]}):
        sums[label]={k:sum(g["counts"].get(label,{}).get(k,0) for g in games) for k in ("losses","goals")}
    sample=np.random.default_rng(1057).integers(0,len(games),(3000,len(games)))
    def values(label,key):
        return np.array([g["counts"].get(label,{}).get(key,0) for g in games])[sample].sum(1)
    share=values("own half","goals")/np.array([g["ga"] for g in games])[sample].sum(1)
    risk=(values("own half","goals")/values("own half","losses"))/(values("opposing half","goals")/values("opposing half","losses"))
    save(OUT/"current-player-turnovers.json",dict(totals=total,zones=sums,
         own_half_goal_share_95pct=np.quantile(share,[.025,.975]).tolist(),
         own_vs_opposing_rate_ratio_95pct=np.quantile(risk,[.025,.975]).tolist(),
         method="Disjoint full medium matches with identical frozen player, system and sampler. Location "
         "is the last observed own possession. Follow the first ensuing uninterrupted opponent possession "
         "to the goal. Credit recognisable goalkeeper touches behind our line to the original shooting "
         "possession. Distance and covering teammates are measured before the ball is lost. Bootstrap "
         "intervals resample entire matches. These are descriptive associations.",matches=games))
    print(total,sums,flush=True)
