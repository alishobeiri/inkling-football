"""Audit the first changed action of paired full matches, including the predicted opponent touch."""
from collections import Counter
from math import hypot
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from test_turnover_duels import DEST
from audit_turnover_steps import metres,bearing_velocity
from match_store import load_match,save


def summarize(stage):
    if not (DEST/f"{stage}.json").is_file():return
    pairs=[];counts=Counter()
    for p in sorted((DEST/stage/"anticipate").glob("match-*.json")):
        a,b=[load_match(DEST/stage/k/p.name) for k in ("anticipate","usual")]
        i=next((i for i,(ra,rb) in enumerate(zip(a["decisions"],b["decisions"])) if ra["reply"]!=rb["reply"]),None)
        counts["games"]+=1
        if i is None:counts["identical_all_game"]+=1;continue
        s=a["decisions"][i]["state"];assert s==b["decisions"][i]["state"]
        n=s["active"];start=metres(s["ours"][n]);ball=metres(s["ball"]);loose=s["possession"][0]==-1
        case=dict(seed=a["seed"],tick=i,loose=loose,shirt=n)
        counts["first_difference"]+=1;counts["before_their_touch"]+=loose
        for mode,g in (("turn",a),("usual",b)):
            rows=g["decisions"][i:i+25];assert len(rows)>=5
            theirs=next((j for j,r in enumerate(rows[1:],1) if r["state"]["possession"][0]==1),None)
            ours=next((j for j,r in enumerate(rows[1:],1) if r["state"]["possession"][0]==0),None)
            stable=all(r["state"]["active"]==n for r in rows[:4])
            pos=metres(rows[3]["state"]["ours"][n])
            radial=bearing_velocity(start,ball,(pos[0]-start[0],pos[1]-start[1]))
            if loose and theirs is not None and theirs<=4 and (ours is None or theirs<ours):counts[f"{mode}_forecast_hit_04s"]+=1
            case[mode]=dict(key=rows[0]["reply"],first_opponent_touch=theirs,first_our_touch=ours,
                            stable=stable,radial=round(radial,3),score=g["score"])
        pairs.append(case)
    kept=[c for c in pairs if all(c[k]["stable"] for k in ("usual","turn"))]
    counts["same_shirt_03s"]=len(kept)
    for k in ("usual","turn"):
        counts[f"{k}_away_03s"]=sum(c[k]["radial"]<-.25 for c in kept)
    save(DEST/f"{stage}-paired-openings.json",dict(counts=counts,events=pairs))
    print(stage,counts)


if __name__=="__main__":
    for stage in ("development","confirmation"):summarize(stage)
