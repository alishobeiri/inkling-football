"""Count how often Inkling steers to the second runner versus keeping its existing heading."""
import json,sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from audit_final_receptions import OUT
from match_store import load_match,save
from pass_defender_assignment import briefing
from passing_targets import held_key
def one(path):
    g=load_match(path);counts=Counter();fs=g["features"];rows=g["decisions"]
    for i,r in enumerate(rows):
        c=briefing(g,i)
        if not c:continue
        move=c[2][0];selected=r["reply"];assert selected in c[2]
        held=held_key(r["state"])
        counts.update(prompts=1,explicit_screen=selected==move,keep_heading=selected=="5",already_aiming=move==held,
                    actively_changed_bearing=(selected==move and move!=held),kept_different_bearing=selected=="5" and move!=held)
    return path.parents[1].name,counts
def run(stage):
    folder=OUT/"full-second"/stage;c={l:Counter() for l in ("medium","hard")}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for l,cs in pool.map(one,sorted(folder.glob("*/screen_second/match-*.json"))):c[l].update(cs)
    save(folder/"screen-choices.json",c);print(c)
if __name__=="__main__":run(sys.argv[1])
