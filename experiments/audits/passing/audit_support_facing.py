"""Compare named support-pass outcomes with the passer's visible movement alignment at the button."""
from collections import Counter,defaultdict
from math import hypot
import json
from scan_early_onside import ROOT
from match_store import load_match,save
from tactical_context import xy

BASE=ROOT/"runs/hard-development/onside-support"
def alignment(s,who):
    mx,my=xy(s["ours"][s["active"]]);x,y=xy(s["ours"][who]);u,v=xy(s["ours_direction"][s["active"]])
    speed=hypot(u,v)*54.4
    if speed<.12:return "slow"
    cos=((x-mx)*u+(y-my)*v)/max(1e-8,hypot(x-mx,y-my)*hypot(u,v))
    return "toward" if cos>=.7 else "across" if cos>=0 else "away"
def run():
    groups=defaultdict(Counter)
    for level in ("medium","hard"):
        gs={}
        for r in json.loads((BASE/"through-contact"/(level+".json")).read_text())["records"]:
            seed=r["seed"]
            if seed not in gs:gs[seed]=load_match(BASE/f"development/{level}/guard/match-{seed}.json")
            s=gs[seed]["decisions"][r["tick"]]["state"];a=alignment(s,r["target"])
            for m in ("hold","usual"):
                c=groups[(a,m)];c.update(total=1);c[r["outcomes"][m]["outcome"]]+=1
    out={" / ".join(k):v for k,v in groups.items()}
    save(BASE/"through-contact"/"facing.json",out);print(out)
if __name__=="__main__":run()
