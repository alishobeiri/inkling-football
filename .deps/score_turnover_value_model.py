"""Check direction-conditioned forecasts against single-button counterfactuals, grouped by seed."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from fit_turnover_action_value import DEST, facts, predict
from match_store import load_match,save
from test_turnover_value_pairs import OUT


def compare(group):
    split=json.loads((OUT/"design.json").read_text())["groups"][group]
    counts=Counter()
    errors=[]
    used=[]
    with np.load(DEST/"action-values.npz") as z:
        model=dict(z)
    trained=np.load(DEST/"examples.npz")["seed"]
    for f in map(Path,split):
        seed=int(f.stem[6:])
        assert seed not in trained
        rows=load_match(f)["decisions"]
        rec=json.loads((OUT/group/f.name.replace("match-","seed-")).read_text())["records"]
        for r in rec:
            state=rows[r["tick"]]["state"]
            a,b=predict(model,np.asarray([facts(state,r[k]) for k in ("base","other")],dtype='f4'))
            ca,cb=np.asarray(r["base_goals"]),np.asarray(r["other_goals"])
            counts["considered"]+=1
            errors.append([*(a-ca)**2,*(b-cb)**2])
            if a[1]-b[1]<.01 or b[0]-b[1]<a[0]-a[1]:
                continue
            used.append(seed)
            counts.update(n=1,base_for=int(ca[0]),other_for=int(cb[0]),base_against=int(ca[1]),other_against=int(cb[1]),
                          prevented=int(ca[1]>cb[1]),introduced=int(ca[1]<cb[1]))
    counts["seeds"]=len(set(used))
    return dict(counts=counts,observed_and_alternate_brier=np.mean(errors,axis=0).tolist())


if __name__=="__main__":
    if sys.argv[1]=="design":
        DEST.mkdir(exist_ok=True)
        save(DEST/"paired-design.json",dict(rule="When both offered controls are steering directions after an own-half loss, consider the incumbent's alternative only if its forecast concession probability is at least one percentage point lower and its net goal probability holds up. Fit from other match seeds only, using geometry and the chosen direction. Compare actual ten-second goals in native forks of the 60 development then 40 reserved fixtures. Require lower concessions, nonworse net goals and at least 30 qualifying pairs in each set before testing a player prompt."))
    else:
        group=sys.argv[1]
        totals=compare(group)
        save(DEST/("paired-"+group+".json"),totals)
        print(totals)
