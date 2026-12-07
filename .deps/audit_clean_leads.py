"""Locate the first goal that breaks a clean sheet and identify the tactics actually active then."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

from match_store import load_match,save
from review_loft_concessions import origin
from test_scoreless_build_out import OUT as BASE,GROUPS as INITIAL
from replicate_scoreless_build_out import OUT as REPEAT,GROUPS as ADDITIONAL


def examine(path):
    game=load_match(path)
    rows=[*game["decisions"],{"state":game["final_state"]}]
    for i in range(1,len(rows)):
        before=rows[i-1]["state"]["score"]
        after=rows[i]["state"]["score"]
        if after[1]>before[1]:
            source=origin(rows,i)
            return dict(seed=game["seed"],goal_frame=i,score_before=before,source=source)
    return dict(seed=game["seed"])


if __name__=="__main__":
    result={}
    for arm in ("usual","build"):
        paths=[study/grp/arm/f"match-{s}.json" for study,cohorts in ((BASE,INITIAL),(REPEAT,ADDITIONAL))
               for grp,seeds in cohorts.items() for s in seeds]
        assert len(paths)==80 and all(path.exists() for path in paths)
        with ProcessPoolExecutor(2) as pool:
            games=list(pool.map(examine,paths))
        c=Counter()
        for g in games:
            if "source" not in g:
                c["clean_sheets"]+=1
                continue
            leading=g["score_before"][0]>0
            turnover=g["source"]["kind"]=="own_half_turnover"
            c.update(first_concessions=1,while_leading=int(leading),own_half_turnover=int(turnover),
                     while_leading_after_own_half_turnover=int(leading and turnover))
        result[arm]=dict(counts=c,matches=games)
    save(REPEAT/"first-concessions.json",result)
    print({k:v["counts"] for k,v in result.items()})
