"""Check whether the coached loft is worth taking with a two-goal lead and more carrying room."""
import re
from audit_pre_receipt_motion import groups
from coach_forward_lofts import wording
from coach_from_final_pass_returns import OUT as COACH
from collect_forward_pass_returns import OUT as EXTRA
from compare_clean_defenses import frozen_json
from finish_forward_pass_returns import OUT as ROLLS
from match_store import load_match,save
from play_crowded_warning import read
from rank_passes_at_full_time import metrics,outcomes

OUT=COACH/"protecting-two-goals"


def main(design=False):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(hypothesis="One full-match coaching example changed a 4-0 into a 4-1. At the first change our lead was 2-0, the carry corridor had 4.8 metres of room and the potential receiver had 2.2 metres. Test a fixed football condition: with a lead of two or more and both the immediate challenger and projected carry corridor farther away than the receiver's projected opponent, keep the existing carry. Use the exact distances shown to Inkling. Score the incremental change to the frozen coached replies against both independently verified continuations. No threshold search. Check a separate 40 and 20 hard-fixture cohort."))
    if design:return
    for group,stage in (("held","second"),("replication","random")):
        replies={(r["seed"],r["tick"]):r["revised"] for r in read(COACH/(group+"-replies.json"))}
        paths=groups()[stage]
        if stage=="random":paths=[p for p in paths if p.name in read(EXTRA/"design.json")["holdout"]]
        records=[];prior=[];revised=[]
        for p in paths:
            cases=read(ROLLS/stage/p.name.replace("match-","seed-"))["records"]
            if not cases:continue
            trace=load_match(p)["decisions"]
            for v in cases:
                t=v["tick"];s=trace[t]["state"];text=wording(trace,t)
                def number(pattern):return float(re.search(pattern,text)[1])
                carry=number(r"next 5 m of your projected path ([\d.]+) m")
                pressure=number(r"Nearest challenger ([\d.]+) m")
                room=number(r"projected opponent gap ([\d.]+) m")
                suppress=s["score"][0]-s["score"][1]>=2 and min(carry,pressure)>room
                used=replies[v["seed"],t]=="h";prior.append(used);revised.append(used and not suppress)
                records.append(dict(seed=v["seed"],delta=(outcomes(v["loft"])-outcomes(v["current"])).tolist(),
                    loss_delta=int(v["short"]["read"]["own_half_loss"])-int(v["short"]["current"]["own_half_loss"])))
        a,b=metrics(records,prior),metrics(records,revised)
        changes=sum(x!=y for x,y in zip(prior,revised,strict=True))
        delta={k:b["change"][k]-a["change"][k] for k in b["change"]}
        save(OUT/(group+".json"),dict(cases=len(records),changes=changes,relative_to_coach=delta,prior=a,guard=b))
        print(group,changes,delta,flush=True)


if __name__=="__main__":
    import sys
    main("--design" in sys.argv)
