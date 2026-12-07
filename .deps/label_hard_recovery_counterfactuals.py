"""Compare the example direction to the stronger policy on the very same Inkling observations."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys

import numpy as np

from audit_pre_receipt_motion import groups
from coach_defensive_examples import OUT as COACH,wait_for
from compare_clean_defenses import frozen_json
from label_hard_carrier_decisions import engine,label
from learn_hard_defensive_examples import OUT as STUDY
from match_store import load_match,save
from passing_targets import held_key
from play_crowded_warning import read
from recovery_examples import UNIT,transition

OUT=STUDY/"same-position-reference"


def main():
    fixtures=groups()
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(groups={g:[p.name for p in fixtures[g]] for g in ("first","screen","second")},
        method="Query the frozen TamakEriFever network from the native observations and preceding seven states and actual buttons from Inkling's hard fixtures. Skip histories containing a control outside the reference action set. Collect every third tick of an own-half defensive transition up to one second. Use forty distinct matches for training the student; compare the reference direction and the actual intervention returns on the other two sets of forty. This is an offline diagnostic. The reference never chooses a live button."))
    with ProcessPoolExecutor(3) as pool:
        for group in ("first","screen","second"):
            (OUT/group).mkdir(exist_ok=True)
            sampled=list(pool.map(partial(label,output=OUT,script=__file__),[(group,p) for p in fixtures[group]]))
            print(group,sum(map(len,sampled)),"exact-state reference labels",flush=True)
    result={}
    for group in ("screen","second"):
        wait_for(COACH/(group+"-outcomes.json"))
        cases={(r["seed"],r["tick"]):r for r in read(COACH/(group+"-outcomes.json"))}
        c=Counter();guided=Counter();regular=Counter();records=[]
        for p in fixtures[group]:
            seed=int(p.stem[6:])
            rows=load_match(p)["decisions"]
            for ref in read(OUT/group/p.name):
                i=ref["tick"]
                if (seed,i) not in cases:continue
                r=cases[seed,i];s=rows[i]["state"];key=ref["button"]
                teacher=key if key in UNIT else held_key(s) if key in ("5","r","R") else None
                old=r["current"] if r["current"] in UNIT else held_key(s)
                al=r["alternative"]
                c["labeled"]+=1;c["same_exact"]+=teacher==al;c["ordinary_exact"]+=teacher==old
                c["predictable_direction"]+=teacher is not None
                same=teacher is not None and np.dot(UNIT[al],UNIT[teacher])>.65
                ordinary=teacher is not None and old is not None and np.dot(UNIT[old],UNIT[teacher])>.65
                c["same_sector"]+=int(same);c["ordinary_sector"]+=int(ordinary)
                favor=bool(same and not ordinary)
                guided.update(r["returns"][r["alternative"] if favor else r["current"]])
                regular.update(r["returns"][r["current"]]);c["restricted_turns"]+=favor
                records.append(dict(seed=seed,tick=i,reference=key,ordinary=r["current"],example=al,
                                    reference_matches_example=bool(same),reference_matches_ordinary=bool(ordinary)))
        result[group]=dict(openings=len(cases),coverage=c,incumbent=regular,direct_reference_filter=guided)
        save(OUT/(group+"-comparison.json"),records)
    save(OUT/"report.json",result)
    print(result,flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        p=Path(sys.argv[2]);group=sys.argv[3]
        rows=load_match(p)["decisions"]
        ticks={i for i in range(1,len(rows)) if (start:=transition(rows,i)) is not None and (i-start)%3==0}
        engine(p,group,ticks)
    else:main()
