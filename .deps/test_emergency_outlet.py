"""Screen a short outlet on the first owned tick under a near tackle, against ordinary and goal-enriched windows."""
from collections import Counter
import json
from math import dist

from audit_first_hard_concessions import OUT,folders
from compare_clean_defenses import frozen_json
from hard_first_touch import situation
from match_store import load_match,save
from probe_hard_first_touch import DEST
from shot_preparation import metres
from short_pass_projection import projected

DATA=OUT/"reactive-receipts"
MODES=("close_forward_outlet","clear_of_second_defender")


def eligible(s,f,mode):
    p=f["passing"]
    if not p or f["phase"]!="receipt" or f["opts"].get("pass")==f["opts"]["usual"] or "pass" not in f["opts"]:
        return False
    if f["gap"]>1.5 or p["room"]<3.2 or p["gain"]<5.44:return False
    if mode==MODES[0]:return True
    start=f["ball"];target=projected(s,"ours",p["shirt"],4)
    vx=target[0]-start[0];vy=target[1]-start[1];length=max(.1,dist(start,target))
    duration=max(3,min(16,length/2))
    for part in (.25,.50,.75):
        ball=(start[0]+part*vx,start[1]+part*vy)
        for j,on in enumerate(s["theirs_active"]):
            if on and j!=f["rival"] and dist(ball,projected(s,"theirs",j,2+duration*part))<2:
                return False
    return True


def evaluate(group):
    counts={m:{k:Counter() for k in ("ordinary","case","control")} for m in MODES}
    for folder in folders()[group]:
        for path in sorted(folder.glob("match-*.json")):
            ordinary=json.loads((DEST/group/path.name).read_text())
            reactive=DATA/group/path.name.replace("match-","seed-")
            special=json.loads(reactive.read_text())["records"] if reactive.exists() else []
            g=load_match(path);rs=g["decisions"]
            for r in [*ordinary,*special]:
                if r.get("phase","receipt")!="receipt":continue
                i=r["tick"];key=r["options"]["usual"];f=situation(rs,i,key)
                group_type=r.get("kind","ordinary")
                for mode in MODES:
                    c=counts[mode][group_type];c["n"]+=1
                    if not eligible(rs[i]["state"],f,mode):continue
                    a=r["arms"]["p"];b=r["arms"][key]
                    c.update(changes=1,gf=a["gf"]-b["gf"],ga=a["ga"]-b["ga"],lost=int(a["lost"])-int(b["lost"]))
    return counts


if __name__=="__main__":
    frozen_json(DATA/"outlet-design.json",dict(method="After a successful targeted pilot on earlier concessions, compare just two "
        "short-pass gates on the first owned tick: immediate opponent within 1.5 m, projected onside outfielder at least "
        "5.44 m upfield with 3.2 m receipt room; optionally require 2 m projected separation from every other opponent "
        "at three points on the route. Require at least 15 ordinary earlier opportunities, zero additional concessions "
        "and nonnegative goal-difference change; rescue at least two earlier known goals with no new matched-control concession. "
        "Require eight ordinary opportunities, no additional concessions or negative goal difference, one goal rescue "
        "and no additional control concession in the recent check before any additional full matches."))
    train=evaluate("earlier");eligible_modes=[]
    for mode,d in train.items():
        v=d["ordinary"]
        if v["changes"]>=15 and v["ga"]<=0 and v["gf"]>=v["ga"] and d["case"]["ga"]<=-2 and d["control"]["ga"]<=0:
            eligible_modes.append(mode)
    selected=max(eligible_modes,key=lambda m:(train[m]["ordinary"]["gf"]-train[m]["ordinary"]["ga"],
                                                -train[m]["case"]["ga"]),default=None)
    result=dict(earlier=train,selected=selected,passed=False)
    if selected:
        v=evaluate("recent")[selected];a=v["ordinary"]
        result.update(recent=v,passed=a["changes"]>=8 and a["ga"]<=0 and a["gf"]>=a["ga"] and v["case"]["ga"]<0 and v["control"]["ga"]<=0)
    save(DATA/"outlet-results.json",result)
    print(json.dumps(result),flush=True)
