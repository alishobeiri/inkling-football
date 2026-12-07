"""Learn when to offer a forward loft from actual paired goal and possession returns."""
from collections import Counter
import sys
from audit_pre_receipt_motion import groups
from compare_clean_defenses import frozen_json
from learn_forward_loft import OUT as STUDY,scene
from match_store import load_match,save
from play_crowded_warning import read
OUT=STUDY/"return-rule"
def predicates(rows,i):
    s=rows[i]["state"];x,t,head,blockers=scene(rows,i)
    return dict(outside_box=s["ball"][0]>-.68,central=abs(s["ball"][1])<.22,space_at_receiver=t["room"]>=4,
                long_gain=t["gain"]>=20,two_blockers=blockers>=2,has_lead=s["score"][0]>0,
                pressure=x[2]<3.5,straight_heading=head=="6")
def cases(mode,group):
    dest=STUDY/(mode+"-replay")/(mode+"-"+group);ps=groups()[group];out=[]
    for p in ps:
        data=read(dest/p.name.replace("match-","seed-"))["records"]
        if not data:continue
        rows=load_match(p)["decisions"]
        for r in data:
            r["conditions"]=predicates(rows,r["tick"]);out.append(r)
    return out
def totals(rows,rule):
    c=Counter();games=set()
    for r in rows:
        use=bool(rule and (rule=="all" or r["conditions"][rule]))
        a=r["arms"]["read" if use else "current"]
        for k in ("gf","ga","own_half_loss","advanced","outlet"):c[k]+=a[k]
        if use and r["chosen"]=="h":c["changes"]+=1;games.add(r["seed"])
    c["changed_games"]=len(games);return c
def qualified(s,a):
    return (s["changes"]>=8 and s["changed_games"]>=5 and s["gf"]-s["ga"]>a["gf"]-a["ga"] and s["ga"]<=a["ga"]
            and s["own_half_loss"]<=a["own_half_loss"] and s["advanced"]>=a["advanced"])
def reward(s):return s["gf"]-1.5*s["ga"]-.20*s["own_half_loss"]+.15*s["advanced"]
def freeze():
    OUT.mkdir(exist_ok=True);frozen_json(OUT/"design.json",dict(rules=["outside_box","central","space_at_receiver","long_gain","two_blockers","has_lead","pressure","straight_heading"],
        training="exact reference recommendations on the initial 40",test="student recommendations on the second 40, then random 60 only for an independent pass",
        method="Use native 30-second counterfactual rewards with the live sampled Inkling decision and independent continuation. Match reward is goals for minus 1.5 times conceded, minus 0.20 per own-half loss, plus 0.15 per controlled 8m advance. Select one of eight predefined simple conditions. Require higher goal difference, no additional concessions, no extra losses in our half, no fewer controlled 8m advances, and at least eight different decisions in five fixtures. If a condition cannot do this in training, stop. Do not select a rule using held rewards."))
def main(stage):
    freeze()
    if stage=="freeze":return
    if stage=="fit":
        rows=cases("reference","screen");base=totals(rows,None);rules=read(OUT/"design.json")["rules"]
        assessed={k:totals(rows,k) for k in rules};good=[k for k,s in assessed.items() if qualified(s,base)]
        rule=max(good,key=lambda k:reward(assessed[k])) if good else None
        frozen_json(OUT/"selection.json",dict(rule=rule,all=totals(rows,"all"),baseline=base,candidates=assessed,states=len(rows)));print("RL rule",rule,flush=True);return
    rule=read(OUT/"selection.json")["rule"]
    if rule is None:return
    rows=cases("student",stage);a=totals(rows,None);b=totals(rows,rule);passed=qualified(b,a)
    result=dict(n=len(rows),baseline=a,selected=b,passed=passed);save(OUT/(stage+".json"),result);print(stage,result,flush=True)
if __name__=="__main__":main(sys.argv[1])
