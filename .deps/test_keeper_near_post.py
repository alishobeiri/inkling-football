"""Compare covering the near post and running out when @ is the keeper facing a ball across goal."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
import json
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache
from match_store import load_match,save
from player_context import KEY_TO_ACTION
from probe_moving_short_target import engine
from sampling_protocol import MENU_SUFFIX
from shot_preparation import metres
from tactical_context import direction
from trace_native_concessions import OUT as PARENT,source

OUT=PARENT/"cover-the-near-post"
SYSTEM=("You control the goalkeeper @ and defend the left goal. Track a ball travelling across goal. "
        "Cover the near post as the ball comes across when the striker could get there first. "
        "Choose one displayed button."+MENU_SUFFIX)


def chance(s):
    if s["mode"]!="normal" or s["active"]!=0 or s["possession"][0]!=-1:return
    bx,by=metres(s["ball"]);u,v=metres(s["ball_direction"]);kx,ky=metres(s["ours"][0]);ku,kv=metres(s["ours_direction"][0])
    if not -57<bx<-44 or not 3.7<abs(by)<27 or s["ball"][2]>2.7 or abs(v)<.50 or by*v>=0 or abs(u)>1.6*abs(v):return
    near=3.2 if by>0 else -3.2
    ticks=(near-by)/v
    if not 2<ticks<19:return
    cross=bx+ticks*u
    if not -56<cross<-46:return
    opp=min((dist(metres(p),(cross,near)),j) for j,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])) if j and on)
    if opp[0]>8:return
    target=(max(-54.2,min(-51.4,cross)),near)
    if dist((kx,ky),target)<1.1:return
    aim=direction(((target[0]-kx-ku)/54.4,(target[1]-ky-kv)/54.4),(0,0))
    if aim=="5":return
    return dict(aim=aim,rival=opp[1],ticks=round(ticks,1))


def cue(s,key):
    f=chance(s)
    if not f or f["aim"]==key or key not in "123456789rRx":return
    return f, (f"The ball is travelling across our goal toward the near post. Their #{f['rival']} is arriving. "
            f"{f['aim']}=cover the near post as the ball arrives | {key}={KEY_TO_ACTION[key].replace('_',' ')}")


def scan(path):
    g=load_match(path);last=-30;es=[]
    for i,r in enumerate(g["decisions"]):
        z=cue(r["state"],r["reply"])
        if z:
            if i-last>20:es.append(dict(seed=g["seed"],tick=i,key=r["reply"],**z[0]))
            last=i
    return es


def files(stage):
    if stage=="focal":return [source("official")/"match-1291233906.json"]
    return sorted(source(stage).glob("match-*.json"))


def plan(stage):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="A recorded own-half turnover ended with their #2 reaching a low cross close to the near post. At times our keeper was manually controlled while moving outfield. Use only public state to identify free balls crossing the goalmouth toward a post and an opposing outfielder able to get near the crossing point. Offer the goalkeeper the near-post direction plus its original button for up to eight ticks only while the danger persists. Check the focal case separately. Test every matching opportunity from 3 independent cohorts of the incumbent and retain only if there are fewer goals conceded without lost scoring on the independent positions. Review the keeper's actual motion from restored native states."))
    dest=OUT/(stage+"-positions.json")
    if not dest.exists():
        with ProcessPoolExecutor(max_workers=2) as pool:
            es=[e for group in pool.map(scan,files(stage)) for e in group]
        if stage=="focal":es=[e for e in es if 1173<=e["tick"]<1197]
        save(dest,es)
    return json.loads(dest.read_text())


def opening(rows,i,key,event,ask):
    f,text=cue(rows[i]["state"],key);assert all(event[k]==v for k,v in f.items())
    return ask(SYSTEM,text)


def follow(rows,start,i,key,event,ask):
    if rows[start]["reply"]!=event["aim"] or any(r["state"]["score"]!=rows[start]["state"]["score"]
            or r["state"]["active"] or r["state"]["mode"]!="normal" or r["state"]["possession"][0]!=-1 for r in rows[start+1:i+1]):return key
    z=cue(rows[i]["state"],key)
    return ask(SYSTEM,z[1]) if z else key


def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");es=plan(stage);seeds={e["seed"] for e in es}
    ps=[p for p in files(stage) if int(p.stem[6:]) in seeds]
    rs=[]
    if ps:
        db=DecisionCache(CACHE,"",(ps[0].parent/"sampler-checkpoint.txt").read_text().strip())
        try:rs=collect(ps,stage,db,OUT,__file__)
        finally:db.db.close()
    assert len(rs)==len(es);cs={}
    for m in ("usual","cover"):
        c=Counter()
        for r in rs:
            a=r["outcomes"][m];c["changed"]+=a["buttons"][0]!=r["event"]["key"]
            for k in ("gf","ga"):c[k]+=a[k]
        cs[m]=c
    save(OUT/(stage+".json"),dict(counts=cs,positions=len(es),events=rs))
    print(stage,len(es),cs,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="--engine":
        engine(Path(sys.argv[2]),sys.argv[3],opening=opening,follow=follow,output=OUT,variant="cover")
    elif sys.argv[1]=="scan":
        for s in sys.argv[2:]:print(s,len(plan(s)),flush=True)
    else:
        for s in sys.argv[1:]:run(s)
