"""Choose a simple race condition from native training replays and check it on untouched matches."""
import json

from branch_running_ball import OUT
from match_store import save

LIMITS=dict(goal_side=[.5], distance=[4,7,10],cover_advantage=[1,4,8],depth=[22,35,48],
            width=[8,16,24],time=[5,8,12],arrival_margin=[0,2.5,5],confidence=[.72,.85,.93])


def accepts(case, rule):
    feature = rule["feature"]
    if feature == "all":
        return True
    values = dict(goal_side=float(case["goal_side"]), distance=case["gap"],
                  cover_advantage=case["support"] - case["gap"], depth=case["depth"],
                  width=case["width"], time=case["eta"],
                  arrival_margin=.78 * case["eta"] + 1.8 - case["gap"], confidence=case["confidence"])
    return values[feature] <= rule["cut"] if rule["below"] else values[feature] > rule["cut"]


def records(group):
    return [dict(seed=g["seed"],**c) for f in sorted((OUT/group).glob("seed-*.json"))
            for g in [json.loads(f.read_text())] for c in g["records"]]


def evaluate(rows,mode,rule):
    total=dict(cases=len(rows),accepted=0,seeds=0,gf=0,ga=0,regain=0,box=0,our_touch=0,dgf=0,dga=0,dregain=0,dbox=0,dtouch=0)
    seeds=set()
    for c in rows:
        base=c["outcomes"]["original"]
        take=mode in c["outcomes"] and accepts(c,rule)
        if take:
            seeds.add(c["seed"])
            total["accepted"]+=1
        use=c["outcomes"][mode] if take else base
        def values(o):
            return (o["gf"],o["ga"],int(o["regain"] is not None and o["regain"]<=30),int(o["box"]),int(o["control"]=="ours"))
        for k,dk,a,b in zip(("gf","ga","regain","box","our_touch"),("dgf","dga","dregain","dbox","dtouch"),values(use),values(base)):
            total[k]+=a;total[dk]+=a-b
    total["seeds"]=len(seeds)
    return total


def qualified(r):
    return r["dga"]<=0 and r["dgf"]>=0 and (r["dga"]<0 or r["dgf"]>0) and r["dbox"]<=0


def fit():
    design=OUT/"conditional-design.json"
    save(design,dict(training_games=80,test_games=60,horizon=160,limits=LIMITS,
         requirement="Compare one route with the original on all opportunities in the same matches. Select a "
         "single condition affecting 20 or more passes in 12 or more training games. Require no extra concessions "
         "or box entries, no goals scored lost, and improvement on at least one score outcome. Check once on "
         "all reserved games with at least 12 eligible passes in 8 matches, then validate in full matches."))
    train=records("train");assert (OUT/"train.json").exists()
    rules=[dict(feature=k,cut=v,below=sign) for k,limits in LIMITS.items() for v in limits for sign in (False,True)]
    rules.append(dict(feature="all"))
    alternatives=[]
    for mode in ("meet","screen"):
        for rule in rules:
            stats=evaluate(train,mode,rule)
            if stats["accepted"]>=20 and stats["seeds"]>=12 and qualified(stats):
                alternatives.append(dict(route=mode,rule=rule,result=stats))
    dest=OUT/"conditional-training.json"
    if not alternatives:
        save(dest,dict(stopped="training"));return
    winner=max(alternatives,key=lambda o:(-o["result"]["dga"],o["result"]["dgf"],-o["result"]["dbox"],
                                          o["result"]["dtouch"],o["result"]["accepted"]))
    save(dest,dict(selected=winner,candidates=len(alternatives)))
    print("selected",winner,flush=True)


def check():
    model=json.loads((OUT/"conditional-training.json").read_text())
    if "selected" not in model:return
    assert (OUT/"test.json").is_file()
    o=model["selected"]
    validation=evaluate(records("test"),o["route"],o["rule"])
    advance=qualified(validation) and validation["accepted"]>=12 and validation["seeds"]>=8
    save(OUT/"conditional-test.json",dict(model=o,validation=validation,advance=advance))
    print("reserved",validation,advance,flush=True)


if __name__=="__main__":
    import sys
    (check if "--test" in sys.argv else fit)()
