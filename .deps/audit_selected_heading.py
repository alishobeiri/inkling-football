"""Check seed-level uncertainty and overlaps between scoring windows for the selected heading."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from test_turnover_value_pairs import OUT,HORIZON
from match_store import load_match,save
from turnover_heading import route,margin


def summarize(names,seed):
    rng=np.random.default_rng(seed)
    selected=json.loads((OUT/"selected.json").read_text())["rule"]
    clusters=[];unique_concessions=set();prevented=set();introduced=set();counts=Counter()
    split=json.loads((OUT/"design.json").read_text())["groups"]
    for stage in names:
        for path in map(Path,split[stage]):
            rows=load_match(path)["decisions"]
            data=json.loads((OUT/stage/path.name.replace("match-","seed-")).read_text())["records"]
            net=np.zeros(2,dtype=int)
            for r in data:
                i=r["tick"]
                if not route(margin(rows[i]["state"],r["base"],r["other"]),selected):continue
                a,b=r["other_goals"],r["base_goals"]
                net+=np.array(a)-np.array(b)
                counts["decision_pairs"]+=1
                if b[1]:
                    j=next(t for t in range(i+1,i+HORIZON+1) if rows[t]["state"]["score"][1]>rows[i]["state"]["score"][1])
                    unique_concessions.add((r["seed"],j))
                    if b[1]>a[1]:prevented.add((r["seed"],j))
                if a[1]>b[1]:introduced.add((r["seed"],i))
            clusters.append(net)
    z=np.array(clusters)
    boots=z[rng.integers(len(z),size=(2000,len(z)))].sum(axis=1)
    return dict(n=counts["decision_pairs"],seeds=len(z),net_goals_for_against=z.sum(axis=0).tolist(),
        distinct_original_goals=len(unique_concessions),original_goals_avoided_in_some_fork=len(prevented),
        branches_introducing_goal=len(introduced),seed_bootstrap_95_goal_changes=np.quantile(boots,[.025,.975],axis=0).tolist())


if __name__=="__main__":
    result={k:summarize([k],i) for i,k in enumerate(("development","confirmation"))}
    save(OUT/"selection-audit.json",result)
    print(result)
