"""Measure who can intervene before contested controls, with all hard matches as the denominator."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist, hypot
import json
from confirm_spaced_clean_results import OUT as CONFIRM, SOURCE
from repeat_random_hard_comparison import OUT as REPEAT
from test_spaced_random_seeds import OUT as RANDOM
from fit_crowded_regain_warning import OUT as STUDY
from match_store import load_match, save
from review_current_hard_goals import cases
from trace_current_home_turnovers import analyze
from trace_native_concessions import scan
from shot_preparation import metres

OUT=STUDY/"pre-reception-motion"

def groups():
    return {"screen":sorted(SOURCE.glob("screen-*/warning/match-*.json")),
            "first":sorted(CONFIRM.glob("first-*/warning/match-*.json")),
            "second":sorted(CONFIRM.glob("second-*/warning/match-*.json")),
            "random":sorted(RANDOM.glob("independent/selected/match-*.json"))+
                     sorted(REPEAT.glob("*/spaced/match-*.json"))}

def shape(s,n):
    body=metres(s["ours"][n]);ball=metres(s["ball"])
    rival=min((dist(body,metres(p)),j,metres(p)) for j,(p,on) in enumerate(zip(s["theirs"],s["theirs_active"])) if on)
    room,j,enemy=rival
    vel=metres(s["ours_direction"][n]);ev=metres(s["theirs_direction"][j])
    def along(v,p,q):
        return sum(a*(b-c) for a,b,c in zip(v,p,q))/max(.001,dist(p,q))
    displacement=tuple(a-b for a,b in zip(body,ball))
    return dict(control=s["active"]==n,side=s["possession"][0],gap=round(dist(body,ball),2),
                room=round(room,2),rival=j,pace=round(hypot(*vel),2),
                toward_rival=round(along(vel,enemy,body),2),rival_closing=round(along(ev,body,enemy),2),
                between=round(along(displacement,enemy,ball),2),
                depth=round(54.4+ball[0],1),sprint="sprint" in s["sticky"] if s["active"]==n else None)

def audit(job):
    g,path=job;dest=OUT/g/path.name
    if dest.exists():return
    game=load_match(path);rows=[*game["decisions"],dict(state=game["final_state"])]
    _,events=cases(path);goals=[e for e in events if e["first"] and e["origin"]=="own_half_turnover"]
    if goals:
        folder=path.parent/"physical-contacts";folder.mkdir(exist_ok=True);scan((path,folder))
        goals=analyze((path,goals,folder/path.name))
    for e in goals:
        n=e["shirt"];i=e["origin_tick"]-e["touch_ticks"]+1
        e["arrival"]=i
        e["before_control"]={k:shape(rows[i-k]["state"],n) for k in (0,1,3,5)
                            if i>=k and rows[i-k]["state"]["mode"]=="normal" and rows[i-k]["state"]["score"]==e["before"]}
    receipts=[]
    for i in range(5,len(rows)-30):
        s=rows[i]["state"];side,n=s["possession"]
        if s["score"][1]:break
        if side!=0 or n<1 or s["mode"]!="normal" or s["ball"][0]>=0 or rows[i-1]["state"]["possession"]==[0,n]:continue
        if any(rows[j]["state"]["mode"]!="normal" or rows[j]["state"]["score"]!=s["score"] for j in range(i-5,i)):continue
        at=shape(s,n)
        if at["room"]>3:continue
        prior=shape(rows[i-3]["state"],n)
        end="loose";duration=0
        for j in range(i+1,i+31):
            z=rows[j]["state"]
            if z["mode"]!="normal" or z["score"]!=s["score"]:end="stoppage";break
            if z["possession"][0]==1:end="theirs";break
            if z["possession"][0]==0 and z["possession"][1]!=n:end="teammate";break
            duration+=int(z["possession"][0]==0)
        receipts.append(dict(tick=i,shirt=n,prior=prior,at=at,end=end,own_ticks=duration))
    save(dest,dict(seed=game["seed"],score=game["score"],first_origin=next((e["origin"] for e in events if e["first"]),None),goals=goals,receipts=receipts))

def summarize(files):
    games=[json.loads(p.read_text()) for p in files]
    goals=[e for g in games for e in g["goals"]];rs=[r for g in games for r in g["receipts"]]
    loss=lambda r:r["end"]=="theirs" and r["own_ticks"]<5
    sets={"all":rs,"actor_controlled":[r for r in rs if r["prior"]["control"]],"actor_not_controlled":[r for r in rs if not r["prior"]["control"]]}
    for condition,f in (("toward",lambda p:p["toward_rival"]>.12),("other_heading",lambda p:p["toward_rival"]<=.12),
                        ("between",lambda p:p["between"]>.2),("not_between",lambda p:p["between"]<=.2)):
        sets[condition]=[r for r in rs if r["prior"]["control"] and f(r["prior"])]
    return dict(matches=len(games),first_origins=Counter(g["first_origin"] for g in games if g["first_origin"]),
                home_goals=len(goals),before_physical_kick=sum(e["recorded_release"] is None for e in goals),
                before={k:dict(available=sum(str(k) in e["before_control"] for e in goals),
                               controlled=sum(e["before_control"].get(str(k),{}).get("control",False) for e in goals),
                               controlled_outfield_before_own_touch=sum(e["shirt"]>0 and e["before_control"].get(str(k),{}).get("control",False) and e["before_control"][str(k)]["side"]!=0 for e in goals)) for k in (1,3,5)},
                contested_receipts={k:dict(total=len(sub),immediate_losses=sum(map(loss,sub))) for k,sub in sets.items()})

def main():
    gs=groups();assert list(map(len,gs.values()))==[40,40,40,60] and len({p.name for ps in gs.values() for p in ps})==180
    for g in gs:(OUT/g).mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(4) as pool:list(pool.map(audit,[(g,p) for g,ps in gs.items() for p in ps]))
    files={g:[OUT/g/p.name for p in ps] for g,ps in gs.items()}
    report={g:summarize(ps) for g,ps in files.items()};report["all"]=summarize(sum(files.values(),[]))
    save(OUT/"report.json",report);print(json.dumps(report["all"]),flush=True)
if __name__=="__main__":main()
