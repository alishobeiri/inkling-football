"""Intervene on one button at three different times around the same native regain."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from math import dist
from random import Random
from statistics import mean

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match,save
from phase_controls import keys_for,options
from shot_preparation import metres
from test_cover_behind_keeper import OUT as CASES,archives

OUT=CASES.parent/"regain-intervention-timing"
OFFSETS=(-4,-2,0)


def recovery(rows,t):
    s=rows[t]["state"];n=s["active"]
    if not n or s["possession"]!=[0,n] or s["mode"]!="normal" or s["ball"][0]>=0 or s["ball"][2]>1.35:
        return False
    if t<8 or dist(metres(s["ours"][n]),metres(s["ball"]))>3:
        return False
    if min(dist(metres(s["ball"]),metres(p)) for p,on in zip(s["theirs"],s["theirs_active"]) if on)>3.5:
        return False
    for j in range(t-1,max(-1,t-24),-1):
        z=rows[j]["state"]
        if z["score"]!=s["score"] or z["mode"]!="normal" or z["possession"][0]==0:
            return False
        if z["possession"][0]==1:
            return True
    return False


def events(path,group):
    rs=load_match(path)["decisions"];seed=int(path.stem[6:])
    if group=="known":
        goals=json.loads((CASES/"turnover-contacts.json").read_text())["cases"]
        return [g["last_own_possession"]-g["continuous_ticks"]+1 for g in goals
                if g["seed"]==seed and g["entry"]=="opponent" and g["continuous_ticks"]<=5 and g["controlled_at_entry"]]
    starts=[]
    for t in range(4,len(rs)-21):
        if (not starts or t-starts[-1]>25) and recovery(rs,t):
            starts.append(t)
    return sorted(Random(seed+72193).sample(starts,min(3,len(starts))))


def summarize_window(states,initial_score):
    ours=theirs=0;gf=ga=0
    for tick,(side,score,mode) in enumerate(states):
        gf,ga=[score[j]-initial_score[j] for j in (0,1)]
        if mode or gf or ga:
            break
        ours+=side==0;theirs+=side==1
    return dict(own=ours,their=theirs,net=ours-theirs,scored=gf,conceded=ga)


def probe(job):
    from football_loop import state
    group,path=job
    dest=OUT/group/path.name
    if dest.exists():
        return json.loads(dest.read_text())
    points=events(path,group)
    g=load_match(path);rs=g["decisions"];fs=g["features"];records=[]
    if points:
        # A duplicated decision frame between neighbouring regains is replayed for each respective endpoint.
        lookup={}
        for at in points:
            for offset in OFFSETS:
                lookup.setdefault(at+offset,[]).append((at,offset))
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0]
                for t,row in enumerate(rs[:max(lookup)+1]):
                    for at,offset in lookup.get(t,[]):
                        z=state(raw,12,fs);assert z==row["state"]
                        snap=env.get_state();base=row["reply"]
                        arms={}
                        allowed=[k for k in keys_for(*options(fs)) if k not in ("w",) and
                                 (k not in ("R","D","x") or k=="R" and "sprint" in z["sticky"] or
                                  k=="D" and "dribble" in z["sticky"] or k=="x" and bool(set(z["sticky"])-{"sprint","dribble"}))]
                        for key in dict.fromkeys([base,*allowed]):
                            env.set_state(snap);observations=[];original_owner=rs[at]["state"]["possession"][1]
                            for j in range(t,at+16):
                                button=key if j==t else rs[j]["reply"]
                                raw_arm=env.step(ids[keys[button]])[0][0]
                                if j+1>=at:
                                    observations.append((int(raw_arm["ball_owned_team"]),[int(v) for v in raw_arm["score"]],int(raw_arm["game_mode"])))
                                if key==base:
                                    assert state(raw_arm,12,fs)==rs[j+1]["state"]
                            if offset==0:
                                observations.insert(0,(0,z["score"],0))
                            assert len(observations)==17
                            arms[key]=summarize_window(observations[1:],rs[at]["state"]["score"])
                        records.append(dict(seed=g["seed"],at=at,offset=offset,base=base,shirt=z["active"],
                            regainer=original_owner,side=z["possession"][0],arms=arms))
                        env.set_state(snap)
                    raw=env.step(ids[row["action"]])[0][0]
            finally:
                env.close()
    save(dest,records);return records


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    known={g["seed"] for g in json.loads((CASES/"turnover-contacts.json").read_text())["cases"] if
           g["entry"]=="opponent" and g["continuous_ticks"]<=5 and g["controlled_at_entry"]}
    paths=list(archives())
    groups={"known":[p for p in paths if int(p.stem[6:]) in known],
            "unselected":[p for p in paths if int(p.stem[6:]) not in known][:40]}
    frozen_json(OUT/"timing-design.json",dict(archives={k:list(map(str,v)) for k,v in groups.items()},
        offsets=OFFSETS,method="At the recorded first reported outfield regain and 0.2 and 0.4 seconds earlier, "
        "replace just one native button. Every subsequent input is the identical archived button at that time. "
        "Compare actual observed team control minus opponent control for 1.6 seconds after the common recorded "
        "regain clock until a restart or goal. The best action in hindsight is a diagnostic upper bound. "
        "Separately sample up to three marked first regains per game from forty other medium fixtures."))
    report={}
    for group,paths in groups.items():
        (OUT/group).mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=4) as pool:
            records=[r for block in pool.map(probe,[(group,p) for p in paths]) for r in block]
        result={}
        for offset in OFFSETS:
            rs=[r for r in records if r["offset"]==offset]
            gains=[max(v["net"] for v in r["arms"].values())-r["arms"][r["base"]]["net"] for r in rs]
            potential=Counter()
            for r in rs:
                for key,a in r["arms"].items():
                    if a["net"]>=r["arms"][r["base"]]["net"]+5:
                        potential[key]+=1
            result[offset]=dict(positions=len(rs),improved_by_five_ticks=sum(g>=5 for g in gains),
                                mean_upper_gain=round(mean(gains),2),improving_buttons=potential)
        report[group]=result;print(group,result,flush=True)
        save(OUT/"timing-results.json",report)


if __name__=="__main__":
    main()
