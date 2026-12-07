"""Keep the backpass fixed and test keeper decisions using real first contacts and shots."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import json,sqlite3,sys
from audit_short_pass_aim import observer
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,CACHE
from evaluate_inkling import DecisionCache,simulator_slot
from finish_ground_outlet_matches import setup
from keeper_passing_lanes import SYSTEM,offer,next_button,lane,LABEL
from match_store import load_match,save
from offside_attempt import initial_request
from passing_targets import held_key
from phase_controls import keys_for,options
from protect_lead_pass import decide
from replay_passing_targets import OUT as PARENT,STAGES,paths
from sampling_protocol import policy_id
from test_target_context_in_replay import OUT as CLIP
from trace_native_concessions import OUT as LOGS

OUT=PARENT/"keeper-reads-the-pass"


def source_rows(path,stage):
    g=load_match(path);rs=g["decisions"]
    if stage=="focal":
        keys={v:k for k,v in keys_for(*options(g["features"])).items()}
        actual=json.loads((CLIP/"ranked/focal-video-trace.json").read_text())["arms"]["ranked"]
        rs=rs[:518]+[dict(r,reply=keys[r["action"]]) if "action" in r else r for r in actual]
    return g,rs


def scan(job):
    stage,path=job;g,rs=source_rows(path,stage);events=[];observed=[]
    touches=[] if stage=="focal" else json.loads((LOGS/stage/path.name).read_text())["touches"]
    for i,r in enumerate(rs[:-1] if stage=="focal" else rs[:-120]):
        s=r["state"];k=r["reply"];aim=held_key(s)
        if (s["possession"]!=[0,0] or s["active"]!=0 or k not in ("p","l") or aim not in LABEL
                or s["ball"][0]>-.6 or not initial_request(rs,i)):continue
        q=offer(rs,i,k)
        if q and (stage!="focal" or i==532):events.append(dict(seed=g["seed"],tick=i,**q))
        if stage=="focal":continue
        # Bind the requested pass to a real ground contact before a rival takes possession.
        for j,t in enumerate(touches):
            if not i<=t["tick"]<i+18 or t["team"]!=0 or t["shirt"]!=0 or t["type"]!="kicked":continue
            if t["action"] not in ("short pass","long pass") or any(z["state"]["mode"]!="normal" or z["state"]["possession"][0]==1 for z in rs[i:t["tick"]+1]):break
            next_touch=next((t2 for t2 in touches[j+1:] if (t2["team"],t2["shirt"])!=(0,0) and t2["tick"]-t["tick"]<=40),None)
            if next_touch and any(z["state"]["mode"]!="normal" or z["state"]["score"]!=s["score"] for z in rs[t["tick"]:next_touch["tick"]+1]):next_touch=None
            observed.append(dict(tick=i,seed=g["seed"],lane=lane(s,aim),warned=bool(q),kick=t,next=next_touch))
            break
    return dict(seed=g["seed"],events=events,observed=observed)


def plan(stage):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Analyze normal-play keeper ground distributions near our goal. Compare the ball's initial corridor to each opponent's projected movement during wind-up and early flight. Distinguish the engine's selected teammate from the first player to physically touch the kicked ball, including first-time shots without a possession flag. In the reviewed backpass branch restore the actual keeper receipt and keep the sender's backpass fixed in every trial. Compare normal play, a hosted lane-aware decision, and diagnostic ground/loft routes from the same state. On other matches test only the original and the hosted warning, including originally successful distributions; observe actual shots and goals for the following twelve seconds or until a goal."))
    f=OUT/(stage+"-positions.json")
    if not f.exists():
        with ProcessPoolExecutor(max_workers=3) as pool:save(f,list(pool.map(scan,[(stage,p) for p in paths(stage)])))
    return json.loads(f.read_text())


def engine(path,stage):
    api=observer()
    from football_loop import state
    g,rs=source_rows(path,stage);seed=g["seed"];fs=g["features"]
    plans=json.loads((OUT/(stage+"-positions.json")).read_text());es={e["tick"]:e for d in plans if d["seed"]==seed for e in d["events"]}
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True);cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    @lru_cache(maxsize=8192)
    def ask(system,text):
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        if hit:return json.loads(hit[0])["key"]
        print(json.dumps([system,text]),flush=True);return json.loads(input())
    def choose(pair):return ask(pair[0]["content"],pair[1]["content"])
    results=[]
    with TemporaryDirectory() as tmp,simulator_slot():
        env,keys,ids=setup(g,path);trace=Path(tmp)/"contacts"
        try:
            raw=env.reset()[0]
            for i in range(max(es)+1):
                if i in es:
                    e=es[i];initial=state(raw,12,fs);assert initial==rs[i]["state"]
                    snap=env.get_state();outcomes={};video={}
                    arms=["usual","warned"]+([a+k for a in ("6","9","3") for k in ("p","l","h")] if stage=="focal" else [])
                    for arm in arms:
                        env.set_state(snap);s=initial;hist=rs[:i].copy();buttons=[];first_control=None;ended=False;live=[]
                        assert api.football_audit_open(bytes(trace))==0
                        for j in range(i,min(i+120,len(g["decisions"]))):
                            age=j-i
                            live.append(s["mode"]=="normal" and s["score"]==initial["score"])
                            if arm=="usual":k=rs[j]["reply"]
                            else:
                                hist.append(dict(frame=j,state=s))
                                if s["active"]!=0 or s["possession"]!=[0,0] or s["mode"]!="normal":ended=True
                                if arm=="warned":
                                    ordinary=decide(dict(g,decisions=hist),j,choose)
                                    if age==0:
                                        assert ordinary==e["key"];k=ask(SYSTEM,e["text"])
                                    else:k=next_button(hist,i,j,ordinary,e,ask) if not ended else ordinary
                                elif not ended and age<=13:
                                    aim,kick=arm
                                    k=kick if age==(0 if aim==held_key(initial) else 1) else aim
                                else:k=decide(dict(g,decisions=hist),j,choose)
                                hist[-1].update(reply=k,action=keys[k])
                            if stage=="focal":video.setdefault(arm,[]).append(dict(frame=j,state=s,action=keys[k]))
                            buttons.append(k);api.football_audit_step(j);s=state(env.step(ids[keys[k]])[0][0],12,fs)
                            if arm=="usual":assert s==rs[j+1]["state"]
                            if not first_control and s["mode"]=="normal" and s["possession"][0]!=-1 and s["possession"]!=[0,0]:
                                first_control=dict(tick=j+1,team=s["possession"][0],shirt=s["possession"][1])
                            if s["score"]!=initial["score"]:break
                        if stage=="focal":video[arm].append(dict(frame=j+1,state=s))
                        api.football_audit_open(None)
                        lines=[line.split() for line in trace.read_text().splitlines()];target={};ts=[]
                        for t in lines:
                            if t[0]=="P":target[t[2],t[3],t[4]]=int(t[8])
                            if t[0]=="T":ts.append(dict(tick=int(t[1]),team=int(t[3]),shirt=int(t[4]),action=int(t[5]),touch=int(t[6]),target=target.get((t[2],t[3],t[4]))))
                        contact=next((x for x,t in enumerate(ts) if t["team"]==t["shirt"]==0 and t["action"] in (4,5,6) and t["touch"]==0 and t["tick"]<i+20),None)
                        first=next((t for t in ts[contact+1:] if (t["team"],t["shirt"])!=(0,0) and t["tick"]-ts[contact]["tick"]<=40
                                   and all(live[ts[contact]["tick"]-i:t["tick"]-i+1])),None) if contact is not None else None
                        shots=[t for t in ts if t["action"]==8 and t["touch"]==0]
                        outcomes[arm]=dict(buttons="".join(buttons),kick=ts[contact] if contact is not None else None,first_touch=first,
                                  first_control=first_control,shots=shots,gf=s["score"][0]-initial["score"][0],ga=s["score"][1]-initial["score"][1])
                    results.append(dict(event=e,outcomes=outcomes));env.set_state(snap)
                    if stage=="focal":save(OUT/"keeper-camera-traces.json",video)
                raw=env.step(ids[rs[i]["action"]])[0][0]
        finally:env.close();db.close();api.football_audit_open(None)
    save(OUT/stage/path.name.replace("match-","seed-"),dict(records=results))


def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");ps=plan(stage);seeds={d["seed"] for d in ps if d["events"]}
    files=[p for p in paths(stage) if int(p.stem[6:]) in seeds];rs=[]
    if files:
        db=DecisionCache(CACHE,"",(files[0].parent/"sampler-checkpoint.txt").read_text().strip())
        try:rs=collect(files,stage,db,OUT,__file__)
        finally:db.db.close()
    assert len(rs)==sum(len(d["events"]) for d in ps)
    sums={}
    for arm in ("usual","warned"):
        c=Counter(cases=len(rs))
        for r in rs:
            a=r["outcomes"][arm];touch=a["first_touch"]
            c.update(gf=a["gf"],ga=a["ga"],their_first=int(bool(touch and touch["team"]==1)),
                     our_first=int(bool(touch and touch["team"]==0)),shots_against=sum(t["team"]==1 for t in a["shots"]),
                     changed=a["buttons"][0]!=r["event"]["key"])
        sums[arm]=c
    save(OUT/(stage+".json"),dict(sums=sums,records=rs));print(stage,sums,flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3])
    else:
        for s in sys.argv[1:]:run(s)
