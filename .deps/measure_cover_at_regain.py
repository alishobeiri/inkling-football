"""Check whether defenders can recognize costly recoveries before choosing a button."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from audit_contested_regains import regains
from audit_defensive_choices import scoring_attacks
from audit_own_half_losses import OUT
from branch_runner_or_carrier import LATEST as OLDER
from match_store import load_match, save
from replay_scoring_regains import LATEST
from test_circulation import OUT as CIRCULATION


def summary(path):
    g=load_match(path)
    rows=g["decisions"]+[dict(state=g["final_state"])]
    scored={r["tick"] for r in scoring_attacks(g)[0]}
    groups={k:Counter() for k in ("zero_or_one","two_or_more")}
    for r in regains(g):
        i=r["tick"]
        s=rows[i]["state"]
        if s["ball"][0]>=0 or r["nearest"]>3 or i+30>=len(rows):
            continue
        n=sum(j not in (0,s["active"]) and on and p[0]<s["ball"][0]
              for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])))
        bucket=groups["zero_or_one" if n<=1 else "two_or_more"]
        bucket.update(chances=1)
        for t in range(i+1,i+31):
            z=rows[t]["state"]
            if z["mode"]!="normal" or z["score"]!=s["score"]:
                break
            if z["possession"][0]==0 and z["ball"][0]>=0:
                break
            if z["possession"][0]==1:
                bucket.update(quick_losses=1,ensuing_goals=t in scored)
                break
    return groups


if __name__=="__main__":
    fresh=Path(json.loads((CIRCULATION/"risky-regains/possession-pass/hosted-receiver/match-result-qualification.json").read_text())["fresh"])
    folders=dict(earlier20=OLDER,earlier40=CIRCULATION/"confirmation/draw",receiver20=fresh,offside20=LATEST)
    seen=set()
    results={}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for stage,folder in folders.items():
            paths=sorted(folder.glob("match-*.json"))
            assert not seen.intersection(p.stem for p in paths)
            seen.update(p.stem for p in paths)
            total={k:Counter() for k in ("zero_or_one","two_or_more")}
            for a in pool.map(summary,paths):
                for k,c in a.items():
                    total[k].update(c)
            results[stage]=total
            print(stage,total,flush=True)
    save(OUT/"cover-visible-before-first-touch.json",dict(matches=len(seen),stages=results,method="Outfielder "
         "has just regained in open play in our half, opponent within 3 m. Count available outfield teammates "
         "closer to our goal on that observation, before the button. Stop at a restart, score, controlled exit "
         "over halfway or three seconds. Follow the immediate opponent possession for a scored goal."))
