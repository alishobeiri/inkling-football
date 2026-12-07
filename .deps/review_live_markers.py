"""Count actual hosted choices to mark a runner, including changes against the usual same-state reply."""
from collections import Counter
from functools import lru_cache
import json
import sqlite3
import sys

from branch_guard_receiver import CACHE,PARENT,PLAYERS,ROOT
from guard_receiver import marking_menu
from match_store import load_match,save
from player_context import messages_at
from sampling_protocol import policy_id


def inspect(stage,neutral=False,resolve=False):
    parent=PLAYERS/("neutral-menus" if neutral else "full-matches")/stage
    stats=Counter()
    offers=Counter()
    followed=Counter()
    changes=Counter()
    from_other_runner=Counter()
    examples=[]
    cp=(PARENT/"sampler-checkpoint.txt").read_text().strip()
    sampler=None
    if resolve:
        from dotenv import load_dotenv
        from evaluate_inkling import DecisionCache
        load_dotenv(ROOT/".env")
        sampler=DecisionCache(CACHE,"",cp)
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=8192)
    def usual_key(a,b):
        value=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,a),b)).fetchone()
        if value:
            return json.loads(value[0])["key"]
        return sampler.choose(b,a) if sampler else None
    try:
        paths=sorted((parent/("matchups" if neutral else "any")).glob("match-*.json"))
        for p in paths:
            g=load_match(p)
            fs=g["features"].copy()
            if neutral:
                fs["marking_menu"]=dict(fs["marking_menu"],mode="neutral")
            else:
                fs.pop("marking_menu")
            ordinary=dict(g,features=fs)
            assert g["finished"] and len(g["decisions"])==3001
            for i,r in enumerate(g["decisions"]):
                cue=marking_menu(g,i)
                if not cue:
                    continue
                marks=cue[2]["targets"]
                offers.update(marks.values())
                key=r["reply"]
                assert key in cue[1]
                if key not in marks:
                    continue
                shirt=marks[key]
                followed[shirt]+=1
                a,b=messages_at(ordinary,i)
                baseline=usual_key(a["content"],b["content"])
                if baseline is None:
                    stats["missing_same_state_reply"]+=1
                elif baseline!=key:
                    changes[shirt]+=1
                    if baseline in marks and marks[baseline]!=shirt:
                        from_other_runner[f"{marks[baseline]} to {shirt}"]+=1
                    if all(v["target"]!=shirt for v in examples):
                        examples.append(dict(seed=g["seed"],frame=i,target=shirt,carrier=r["state"]["possession"][1],
                                             controlled=r["state"]["active"],usual=baseline,selected=key,prompt=cue[0][1]["content"]))
            stats.update(matches=1,gf=g["score"][0],ga=g["score"][1])
    finally:
        db.close()
        if sampler:
            sampler.db.close()
    save(parent/"marking-choices.json",dict(totals=stats,offered=offers,selected=followed,comparison="same menu without runner information" if neutral else "usual prompt",
         changed_same_state=changes,changes_between_targets=from_other_runner,examples=examples))
    print(stats,offers,followed,changes)


if __name__=="__main__":
    inspect(sys.argv[1],"--neutral" in sys.argv,"--resolve" in sys.argv)
