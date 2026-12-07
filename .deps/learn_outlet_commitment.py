"""Use paired reactive pass rollouts to learn when keeping a receiver in mind pays off."""
import json
from itertools import product
from math import dist

from compare_clean_defenses import frozen_json
from match_store import load_match,save
from pass_release_routes import route
from shot_preparation import metres
from test_two_touch_receivers import OUT as PARENT, QUAL

OUT=PARENT/"conditional-commitment"
ARMS=("usual","two_touch","remembered")
SPLITS=[("all",0),("pressure",2),("depth",22),("progress",0),("receiver_room",6),("lane",3.5)]


def features(state, aim):
    player=state["active"];me=metres(state["ours"][player])
    pressure=min(dist(me,metres(p)) for p,on in zip(state["theirs"],state["theirs_active"]) if on)
    target=route(state,aim,"p")
    return dict(pressure=pressure,depth=54.4+me[0],progress=target["gain"],receiver_room=target["room"],lane=target["lane"])


def examples():
    rows=[]
    for path in sorted((PARENT/"remembered").glob("seed-*.json")):
        alternate=json.loads(path.read_text())["records"]
        if not alternate:
            continue
        base={r["tick"]:r for r in json.loads((PARENT/"forks"/path.name).read_text())["records"]}
        seed=alternate[0]["seed"]
        group="first" if seed<18965 else "second"
        g=load_match(QUAL/group/"usual"/f"match-{seed}.json")
        for r in alternate:
            tick=r["tick"]
            old=base[tick]
            assert old["offer"]==r["offer"]
            f=features(g["decisions"][tick]["state"],r["offer"]["aim"])
            combined={**old["arms"],**r["arms"]}
            y={arm:{k:combined[arm][k] for k in ("gf","ga","own_half_loss","outlet","progress")} for arm in ARMS}
            rows.append(dict(seed=seed,tick=tick,phase=group,features=f,y=y))
    return rows


def reward(y):
    return y["gf"]-y["ga"]-.10*y["own_half_loss"]+.05*y["outlet"]


def arm_for(rule,r):
    key,threshold=rule["split"]
    return rule["arms"][int(key!="all" and r["features"][key]>=threshold)]


def metrics(rows,rule):
    actions=[r["y"][arm_for(rule,r)] for r in rows]
    return dict(n=len(rows),reward=round(sum(map(reward,actions)),4),**{k:sum(a[k] for a in actions) for k in actions[0]})


def best(rows):
    candidates=[]
    for key,cut in SPLITS:
        for arms in product(ARMS,repeat=2):
            if (arms[0]==arms[1])!=(key=="all"):
                continue
            rule={"split":[key,cut],"arms":list(arms)}
            if key!="all" and any(len({r["seed"] for r in rows if (r["features"][key]>=cut)==side})<5 for side in (True,False)):
                continue
            score=metrics(rows,rule);prior=metrics(rows,BASE)
            if score["ga"]>prior["ga"] or score["own_half_loss"]>prior["own_half_loss"]:
                continue
            changed=sum(arm_for(rule,r)!="usual" for r in rows)
            candidates.append((score["reward"]-(.5 if key!="all" else 0),-changed,rule))
    return max(candidates,key=lambda item:item[:2])[2]


BASE={"split":["all",0],"arms":["usual","usual"]}

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(arms=list(ARMS),splits=[list(x) for x in SPLITS],
        reward="Goal difference over 15 seconds minus 0.10 for losing possession in our half plus 0.05 for a completed outlet.",
        method="Train on the first seed group of the 63 paired reactive windows. Penalize a split by half a goal, "
        "require five different matches per side, no additional development concessions or own-half losses, and "
        "evaluate leave-one-game-out. Freeze the fit before looking at the second group. Require positive held "
        "return, no extra concessions or own-half losses, and positive development cross-validation to take into full games."))
    rows=examples()
    assert len(rows)==len({(r["seed"],r["tick"]) for r in rows})==63
    train=[r for r in rows if r["phase"]=="first"]
    rule=best(train)
    oof=0
    for seed in {r["seed"] for r in train}:
        fold=[r for r in train if r["seed"]==seed]
        model=best([r for r in train if r["seed"]!=seed])
        oof+=metrics(fold,model)["reward"]-metrics(fold,BASE)["reward"]
    frozen_json(OUT/"model.json",dict(rule=rule,oof_lift=round(oof,4)))
    held=[r for r in rows if r["phase"]=="second"]
    assert not {r["seed"] for r in train}.intersection(r["seed"] for r in held)
    data={g:{m:metrics(d,v) for m,v in {"usual":BASE,"learned":rule}.items()} for g,d in (("development",train),("confirmation",held))}
    a,b=data["confirmation"]["usual"],data["confirmation"]["learned"]
    passes=oof>0 and b["reward"]>a["reward"] and b["ga"]<=a["ga"] and b["own_half_loss"]<=a["own_half_loss"]
    report=dict(rule=rule,development_oof_lift=round(oof,4),groups=data,qualified=passes)
    save(OUT/"results.json",report)
    print(json.dumps(report))
