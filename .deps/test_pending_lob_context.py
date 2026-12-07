"""Compare repeating the lob input with keeping its newly chosen direction through contact."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from math import dist
import json
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache
from incoming_ball_approach import HEADINGS
from match_store import load_match,save
from offside_attempt import initial_request
from outlet_windup import windup
from passing_targets import held_key
from probe_moving_short_target import engine
from sampling_protocol import MENU_SUFFIX
from shot_preparation import metres
from test_lob_followthrough import OUT as PREVIOUS
from trace_native_concessions import source

OUT=PREVIOUS.parent/"describing-a-lob-already-requested"
SYSTEM=("You control @ and defend the left goal. The direction held before foot contact affects the lob. "
        "Give the receiver time for the next touch. Choose one shown button."+MENU_SUFFIX)


def cue(rows,i,key):
    if key!="h" or i<2:return
    s=rows[i]["state"];n=s["active"];aim=held_key(s)
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n] or s["ball"][0]>=0 or aim not in HEADINGS:return
    # Require a real turn after the original request and before this repeat.
    for j in range(i-1,max(-1,i-11),-1):
        r=rows[j];z=r["state"]
        if z["active"]!=n or z["possession"]!=[0,n] or z["mode"]!="normal" or z["score"]!=s["score"]:return
        if r["reply"] in ("p","l","s"):return
        if r["reply"]=="h" and initial_request(rows,j):break
    else:return
    states=[r["state"] for r in rows[j:i+1]]
    if held_key(states[0])==aim or not any(r["reply"]==aim for r in rows[j+1:i]) or not windup(states,n):return
    me=metres(s["ours"][n])
    gap=min(dist(me,metres(p)) for p,on in zip(s["theirs"],s["theirs_active"]) if on)
    text=(f"You requested a lob {(i-j)/10:.1f} s ago, then turned {HEADINGS[aim]}. The ball is still with @. "
          f"The nearest opponent is {gap:.0f} m from you. The receiver depends on the aim at contact. "
          f"{aim}=hold {HEADINGS[aim]} through the kick | h=press lob again")
    return dict(key=key,start=j,aim=aim,text=text)


def opening(rows,i,key,event,ask):
    f=cue(rows,i,key);assert f and all(event[k]==v for k,v in f.items())
    return ask(SYSTEM,f["text"])


def scan(path):
    g=load_match(path);rs=g["decisions"];seen=set();events=[]
    for i,r in enumerate(rs[:-130]):
        q=cue(rs,i,r["reply"])
        if q and q["start"] not in seen:
            events.append(dict(seed=g["seed"],tick=i,**q));seen.add(q["start"])
    return events


def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Once per own-half lob request, when the carrier chose a new heading after the request and now wants to press lob again while still in possession and before visible release, tell Inkling exactly what has already been requested. Describe the current aim and pressure on the passer without claiming a particular receiver is free. Offer the repeat and the movement button that keeps the new direction. Let the usual policy resume after this single decision. Compare full native rollouts through 13 seconds on two separate medium groups. Require at least ten changes, no increase in shots or goals conceded, no fewer goals scored, and a strict defensive gain or more completions."))
    if stage=="focal":
        from render_ground_outlet_shape import PATH
        paths=[PATH]
    else:paths=sorted(source(stage).glob("match-*.json"))
    pos=OUT/(stage+"-positions.json")
    if not pos.exists():
        with ProcessPoolExecutor(max_workers=3) as pool:es=[e for sub in pool.map(scan,paths) for e in sub]
        if stage=="focal":
            es=[e for e in es if e["start"]==518];assert len(es)==1
        save(pos,es)
    es=json.loads(pos.read_text());seeds={e["seed"] for e in es}
    ps=[p for p in paths if int(p.stem[6:]) in seeds];rs=[]
    if ps:
        db=DecisionCache(CACHE,"",(ps[0].parent/"sampler-checkpoint.txt").read_text().strip())
        try:rs=collect(ps,stage,db,OUT,__file__)
        finally:db.db.close()
    assert len(es)==len(rs);stats={}
    for m in ("usual","pending"):
        vs=[r["outcomes"][m] for r in rs]
        stats[m]=dict(cases=len(vs),changed=sum(v["buttons"][0]!=r["event"]["key"] for r,v in zip(rs,vs)),
                  gf=sum(v["gf"] for v in vs),ga=sum(v["ga"] for v in vs),shots_against=sum(len(v["shots"]) for v in vs),
                  completed=sum(v["first"][0]=="completed" for v in vs))
    save(OUT/(stage+".json"),dict(records=rs,stats=stats));print(stage,stats,flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3],opening=opening,output=OUT,variant="pending",measure_defense=True)
    else:
        for stage in sys.argv[1:]:run(stage)
