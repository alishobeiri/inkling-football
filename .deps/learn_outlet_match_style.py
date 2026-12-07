"""Estimate the full-time return of two passing styles from identical match prefixes."""
from itertools import product
from pathlib import Path
import json

from compare_clean_defenses import frozen_json
from learn_outlet_commitment import features
from match_analysis import score_totals
from match_store import load_match, save
from outlet_pass_intent import opening
from qualify_outlet_pass_memory import GROUPS, OUT as PARENT
from summarize_hard_defense_rl import compare

OUT=PARENT/"learned-match-style"
SPLITS=[("all",0),("leading",.5),("depth",22),("pressure",2.0),("progress",0),("minute",45)]
BASE=dict(split=["all",0],arms=["usual","usual"])


def sample(group,seed):
    usual=load_match(PARENT/group/"usual"/f"match-{seed}.json")
    memory=load_match(PARENT/group/"memory"/f"match-{seed}.json")
    first=next((i for i,r in enumerate(memory["decisions"]) if "outlet_intent" in r),None)
    n=3001 if first is None else first
    for a,b in zip(usual["decisions"][:n],memory["decisions"][:n],strict=True):
        assert a["reply"]==b["reply"] and a["state"]==b["state"]
    geometry=None
    if first is None:
        assert usual["final_state"]==memory["final_state"]
    else:
        row=usual["decisions"][first]
        other=memory["decisions"][first]
        assert row["state"]==other["state"] and other["outlet_intent"]["original"]==row["reply"]
        offer=opening(usual["decisions"],first,row["reply"])
        assert offer["aim"]==other["outlet_intent"]["aim"] and offer["receiver"]==other["outlet_intent"]["receiver"]
        geometry=features(row["state"],offer["aim"])
        geometry.update(leading=int(row["state"]["score"][0]>row["state"]["score"][1]),minute=90*first/3000)
    return dict(seed=seed,tick=first,features=geometry,usual=usual["score"],memory=memory["score"])


def action(rule,features):
    if features is None:
        return "usual"
    key,cut=rule["split"]
    return rule["arms"][int(key!="all" and features[key]>=cut)]


def scores(rule,rows):
    return [r[action(rule,r["features"])] for r in rows]


def reward(score):
    gf,ga=score
    return gf-ga+.5*int(gf>0 and ga==0)


def fit(rows):
    best=(0,0)
    selected=BASE
    for key,cut in SPLITS:
        for arms in product(("usual","memory"),repeat=2):
            if (arms[0]==arms[1])!=(key=="all"):
                continue
            rule=dict(split=[key,cut],arms=list(arms))
            if key!="all" and any(sum(r["features"] is not None and (r["features"][key]>=cut)==side for r in rows)<5 for side in (False,True)):
                continue
            ys=scores(rule,rows)
            new,old=score_totals(ys),score_totals(scores(BASE,rows))
            if new["goals_against"]>old["goals_against"] or new["clean_wins"]<old["clean_wins"] or new["wins"]<old["wins"]:
                continue
            gain=sum(reward(y)-reward(r["usual"]) for r,y in zip(rows,ys))
            rank=(gain-(1 if key!="all" else 0),-sum(action(rule,r["features"])=="memory" for r in rows))
            if rank>best:
                selected,best=rule,rank
    return selected


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(splits=[list(s) for s in SPLITS],groups=GROUPS,
        reward="Full-match goal difference plus 0.5 per clean win.",
        method="Use verified paired full games with identical actions and states until the first optional outlet decision. "
        "Select a single passing style for the rest of a match using only this first opening. This makes the observed full-match "
        "return exact for either choice on each archived fixture. Refuse a development tradeoff in wins, clean wins, or concessions. "
        "Fit on the first twenty with a one-goal complexity penalty and five games in each leaf. Freeze before evaluating the second "
        "twenty. To qualify for fresh games require positive leave-one-game-out return on development, positive held return, at least "
        "as many held wins and clean wins, no extra held goals against and at least 95 percent of held goals scored."))
    records={}
    for group in GROUPS:
        path=OUT/(group+"-examples.json")
        data=[sample(group,s) for s in GROUPS[group]]
        frozen_json(path,data)
        records[group]=data
        if group=="first":
            rule=fit(data)
            cv=sum(reward(r[action(fit(data[:i]+data[i+1:]),r["features"])])-reward(r["usual"]) for i,r in enumerate(data))
            frozen_json(OUT/"policy.json",dict(rule=rule,development_held_match_reward=cv))
    reports={}
    for group,rows in records.items():
        pair={"usual":scores(BASE,rows),"trained":scores(rule,rows)}
        reports[group]=dict(usual=score_totals(pair["usual"]),learned=score_totals(pair["trained"]),
                            used=sum(action(rule,r["features"])=="memory" for r in rows),paired=compare(pair,"usual"))
    held=reports["second"];a=held["usual"];b=held["learned"]
    gain=sum(reward(y)-reward(r["usual"]) for r,y in zip(records["second"],scores(rule,records["second"])))
    passed=bool(cv>0 and gain>0 and b["wins"]>=a["wins"] and b["clean_wins"]>=a["clean_wins"]
                and b["goals_against"]<=a["goals_against"] and b["goals_for"]>=.95*a["goals_for"])
    report=dict(model=rule,oof=cv,held_reward_lift=gain,groups=reports,eligible_for_fresh=passed)
    save(OUT/"results.json",report)
    print(json.dumps(report))
