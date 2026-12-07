"""Keep an onside outlet in the prompt through the turn, short pass and wind-up."""
from collections import Counter
from math import dist
from pathlib import Path
import json
import re
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache
from match_store import save
from moving_offside import projection
from onside_passing import POWER,margin
from passing_targets import held_key,receivers,receiver_on_heading
from player_context import KEY_TO_ACTION
from probe_moving_short_target import engine
from sampling_protocol import MENU_SUFFIX
from tactical_context import lane_gap,xy
from test_native_receiver_warning import OUT as WARNING, first, folder

OUT=WARNING/"finish-the-outlet"
SYSTEM=("You control @. You chose an onside teammate in support. A short pass has a wind-up. "
        "While that lane stays open, aim at your teammate until the ball leaves your foot. "
        "Choose one displayed button."+MENU_SUFFIX)

def follow(rows,start,i,k,event,ask):
    n=event["support"]
    if n is None:return k
    match=re.search(r"([p1-9])=(?:turn toward onside|short ground pass toward onside)",event["text"])
    if not match or rows[start]["reply"]!=match[1]:return k
    orig=rows[start]["state"];s=rows[i]["state"];a=orig["active"]
    if any(r["state"]["possession"]!=[0,a] or r["state"]["active"]!=a or r["state"]["score"]!=orig["score"] or
           r["state"]["mode"]!="normal" for r in rows[start+1:i+1]):return k
    aim=held_key(orig) if match[1]=="p" else match[1]
    if not aim or not s["ours_active"][n] or max(margin(s,n),projection(s,n,4))>-.5:return k
    if held_key(s)!=aim:return k
    pitch=receivers(s,rows[i-1]["state"]);shirt,x,y=receiver_on_heading(*pitch,aim,POWER["p"])
    opponents=[xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
    if shirt!=n or min(dist((x,y),p) for p in opponents)*54.4<2 or lane_gap(pitch[:2],(x,y),opponents)*54.4<1.3:return k
    previous=[r["reply"] for r in rows[start:i]]
    if any(button not in (aim,"p","5","r") for button in previous):return k
    if "p" in previous:
        if k in (aim,"5","r"):return k
        line=f"Short pass to onside #{n} is winding up. {aim}=hold the aim toward #{n} until contact"
    else:
        if i-start>2 or k=="p":return k
        line=f"You have turned to onside #{n}. The lane is open. p=play the short pass to #{n}"
    return ask(SYSTEM,line+" | "+k+"="+KEY_TO_ACTION[k].replace("_"," "))

def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="The earlier warning was often followed by another forward input during a short outlet's wind-up. Keep the same initial menu and ask Inkling whether to finish its chosen short pass only while the same named teammate and lane remain open. Use the same 60 matched positions to diagnose the refinement. Compare to both original controls; require fewer offsides than the deployed player in each group, at least its controlled time and goals for and no extra concessions. Any improvement would need replication in fresh games."))
    es=json.loads((WARNING/(stage+"-positions.json")).read_text());save(OUT/(stage+"-positions.json"),es)
    seeds=sorted({e["seed"] for e in es});src=folder(stage);cp=(src/"sampler-checkpoint.txt").read_text().strip()
    db=DecisionCache(CACHE,"",cp)
    try:rows=collect([src/f"match-{s}.json" for s in seeds],stage,db,OUT,__file__)
    finally:db.db.close()
    original=json.loads((WARNING/(stage+".json")).read_text())
    prev={(r["event"]["seed"],r["event"]["tick"]):r["outcomes"] for r in original["events"]}
    c=Counter();different=0
    for r in rows:
        e=r["event"];earlier=prev[e["seed"],e["tick"]];v=r["outcomes"]["finish"]
        assert earlier["usual"]==r["outcomes"]["usual"] and earlier["warning"]["buttons"][0]==v["buttons"][0]
        different+=earlier["warning"]["buttons"]!=v["buttons"]
        c[v["first"][0]]+=1
        for k in ("gf","ga","owned_ticks"):c[k]+=v[k]
    b=Counter(original["counts"]["usual"]);passed=(different>0 and c["offside"]<b["offside"] and c["owned_ticks"]>=b["owned_ticks"] and c["gf"]>=b["gf"] and c["ga"]<=b["ga"])
    save(OUT/(stage+".json"),dict(positions=len(rows),different_first_eight=different,passed=passed,usual=b,warning=original["counts"]["warning"],finish=c,events=rows))
    print(stage,passed,different,c,flush=True)

if __name__=="__main__":
    if sys.argv[1]=="--engine":engine(Path(sys.argv[2]),sys.argv[3],opening=first,follow=follow,output=OUT,variant="finish")
    else:run(sys.argv[1])
