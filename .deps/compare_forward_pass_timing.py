"""Count failed pass requests as well as realized contacts in the hard teacher comparison."""
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from audit_short_pass_aim import observer
from benchmark_reference_hard import OUT as BENCH
from evaluate_inkling import DIFFICULTIES,simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match,save
from play_closing_motion import OUT as MATCHES
from play_crowded_warning import read
from player_context import ACTIONS
from shot_preparation import metres

OUT=BENCH/"pass-request-timing"
KICKS={"short_pass":4,"long_pass":5,"high_pass":6}


def trace(job):
    seed,agent=job;dest=OUT/agent/f"seed-{seed}.json"
    if dest.is_file():
        stored=read(dest)
        if all(r.get("touch_schema")==2 for r in stored):return stored
    api=observer()
    from football_loop import football
    if agent=="inkling":
        source=MATCHES/"screen-1/current"/f"match-{seed}.json";g=load_match(source);bs=[r["action"] for r in g["decisions"]]
    else:
        g=read(BENCH/f"seed-{seed}.json");bs=[ACTIONS[b] for b in g["actions"]]
    with TemporaryDirectory() as temp,simulator_slot():
        if agent=="inkling":env,_,ids=setup(g,source)
        else:
            env=football.create_environment(env_name=DIFFICULTIES["hard"],representation="raw",other_config_options=dict(game_engine_random_seed=seed,episode_number=seed%2,action_set="default",render_resolution_x=960,render_resolution_y=540))
            ids={k:i for i,k in enumerate(ACTIONS)}
        f=Path(temp)/"touches";attempts=[];frames=[];age=0;owner=-1;prior=-100
        try:
            raw=env.reset()[0];assert api.football_audit_open(bytes(f))==0
            for i,b in enumerate(bs):
                mode=int(raw["game_mode"]);side=int(raw["ball_owned_team"]);n=int(raw["active"]);ball=metres(raw["ball"])
                if mode or side!=0 or owner!=n or n!=int(raw["ball_owned_player"]):age=0;prior=-100
                else:age+=1
                owner=n if not mode and side==0 and n==int(raw["ball_owned_player"]) else -1
                if owner>0 and b in KICKS and ball[0]<0:
                    if i-prior>5:
                        pos=metres(raw["left_team"][n]);opps=[metres(p) for j,p in enumerate(raw["right_team"]) if raw["right_team_active"][j]]
                        attempts.append(dict(tick=i,shirt=n,role=int(raw["left_team_roles"][n]),key=b,depth=float(ball[0]),width=float(abs(ball[1])),
                                             age=age,gap=min(dist(pos,p) for p in opps)))
                    prior=i
                frames.append((mode,tuple(map(int,raw["score"])),side,int(raw["ball_owned_player"]),float(ball[0])))
                api.football_audit_step(i);o,_,done,_=env.step(ids[b]);raw=o[0]
            assert done and list(raw["score"])==g["score"] and len(frames)==3001
        finally:
            api.football_audit_open(None);env.close()
        touches=[tuple(map(int,l.split()[1:])) for l in f.read_text().splitlines() if l.startswith("T ")]
    indexes=[t[0] for t in touches]
    for r in attempts:
        i=r["tick"];n=r["shirt"];kick=None;next_touch=None;other=None
        for idx in range(bisect_left(indexes,i),len(touches)):
            t,ms,side,shirt,act,kind=touches[idx]
            if t>=len(frames) or t-i>50 or frames[t][0] or frames[i][1]!=frames[t][1]:break
            if side or shirt!=n:
                other=(t,side,shirt);break
            if act in (4,5,6,7,8) and not kind:
                if act==KICKS[r["key"]] and t-i<=15:kick=(idx,t)
                break
        if kick:
            for t,_,side,shirt,_,_ in touches[kick[0]+1:]:
                if t>=len(frames) or t-kick[1]>50 or frames[t][0] or frames[i][1]!=frames[t][1]:break
                if side or shirt!=n:next_touch=(t,side,shirt);break
        r.update(touch_schema=2,kicked=kick is not None,teammate=bool(next_touch and next_touch[1]==0),
                 interrupted=bool(other and other[1]==1),advanced=bool(next_touch and not next_touch[1] and frames[next_touch[0]][4]-r["depth"]>=8),
                 delay=kick[1]-i if kick else None)
    save(dest,attempts);return attempts


def describe(rs):
    return dict(n=len(rs),release=sum(r["kicked"] for r in rs),next_teammate=sum(r["teammate"] for r in rs),
                advanced=sum(r["advanced"] for r in rs),opponent_first=sum(r["interrupted"] for r in rs),
                median_gap_m=round(median(r["gap"] for r in rs),2) if rs else None,
                median_age_ticks=median(r["age"] for r in rs) if rs else None)


def main():
    seeds=read(BENCH/"design.json")["seeds"];reports={}
    with ProcessPoolExecutor(2) as pool:
        for a in ("inkling","reference"):
            (OUT/a).mkdir(parents=True,exist_ok=True)
            rs=[r for game in pool.map(trace,[(s,a) for s in seeds]) for r in game]
            high=[r for r in rs if r["key"]=="high_pass"]
            reports[a]=dict(by_button={k:describe([r for r in rs if r["key"]==k]) for k in KICKS},
                loft_by_gap={n:describe([r for r in high if lo<=r["gap"]<hi]) for n,lo,hi in (("under_3m",0,3),("3_to_6m",3,6),("over_6m",6,200))},
                loft_by_age={n:describe([r for r in high if lo<=r["age"]<hi]) for n,lo,hi in (("first_three_ticks",0,3),("settled",3,3002))})
    save(OUT/"report.json",reports);print({k:v["by_button"]["high_pass"] for k,v in reports.items()},flush=True)


if __name__=="__main__":
    main()
