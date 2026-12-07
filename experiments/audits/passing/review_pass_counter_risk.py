"""Count actual pass outcomes and trace the first changed action on matched fixtures."""
from collections import Counter
import json
import sys

from fit_pass_counter_risk import OUT,consequence
from match_store import load_match,save
from opponent_receiver import weights
from pass_counter_risk import POWER,briefing,pass_facts,predictions,ready
from pass_comparison import briefing as comparison

NAMES=("lost","dangerous","created","conceded_in_sequence","scored_in_sequence","completed")


def report(folder,cfg):
    model=weights(cfg["path"],cfg["sha256"])
    result=Counter()
    flagged=Counter()
    for p in sorted(folder.glob("match-*.json")):
        g=load_match(p)
        rows=g["decisions"]+[dict(state=g["final_state"])]
        result.update(matches=1,gf=g["score"][0],ga=g["score"][1])
        for i,row in enumerate(rows[:-140]):
            k=row["reply"]
            if k not in POWER or not ready(rows,i):
                continue
            y=consequence(rows,i)
            vec,_=pass_facts(rows,i,k)
            _,danger,_=predictions(vec,model)
            score=dict(zip(NAMES,map(int,y)))
            result.update(score,attempts=1)
            if danger>=cfg["threshold"]:
                flagged.update(score,attempts=1)
    return dict(all=result,flagged=flagged)


def first(folder,mode):
    cases=[]
    for p in sorted((folder/mode).glob("match-*.json")):
        base=load_match(folder/"original"/p.name)
        g=load_match(p)
        left,right=base["decisions"],g["decisions"]
        for i,(a,b) in enumerate(zip(left,right,strict=True)):
            assert a["state"]==b["state"]
            if a["reply"]==b["reply"]:
                continue
            cue=(comparison if "pass_comparison" in g["features"] else briefing)(g,i)
            assert cue and b["reply"] in cue[1]
            cases.append(dict(seed=g["seed"],tick=i,shirt=a["state"]["active"],original=a["reply"],
                selected=b["reply"],prompt=cue[0],base_outcome=dict(zip(NAMES,consequence(left,i))),
                updated_outcome=dict(zip(NAMES,consequence(right,i)))))
            break
    return cases


if __name__=="__main__":
    stage=sys.argv[1]
    project=OUT/(sys.argv[2] if len(sys.argv)>2 else "full-matches")
    data=json.loads((project/(stage+".json")).read_text())
    folder=project/stage
    cfg=json.loads((OUT/"calibration.json").read_text())["config"]
    counts={m:report(folder/m,cfg) for m in data}
    pairs={m:first(folder,m) for m in data if m!="original"}
    for m,r in counts.items():
        assert r["all"]["matches"]==len(data[m]["scores"])
        assert (r["all"]["gf"],r["all"]["ga"])==(data[m]["goals_for"],data[m]["goals_against"])
        print(m,r,flush=True)
    save(folder/"pass-outcomes.json",dict(modes=counts,first_changes=pairs))
