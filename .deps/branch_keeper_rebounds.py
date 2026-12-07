"""Check whether a single outfield input can affect either of the recorded rebound goals."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audit_keeper_rebounds import OUT,sources
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_store import load_match,save
from phase_controls import native_controls,options,keys_for
from tactical_context import direction,xy

def case(job):
    path,events=job
    g=load_match(path);seed=g["seed"];rows=g["decisions"];fs=g["features"];names,idx,_=native_controls(*options(fs))
    buttons={k:idx[name] for k,name in keys_for(*options(fs)).items()};starts={c["tick"]+delta:(c,delta) for c in events for delta in (-3,0,2)}
    records=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(game_engine_random_seed=seed,episode_number=seed%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
        try:
            obs=env.reset()[0]
            for i,row in enumerate(rows[:max(starts)+1]):
                if i in starts:
                    event,delta=starts[i];s=state(obs,12,fs);assert s==row["state"]
                    snap=env.get_state();n=s["active"];b=xy(s["ball"]);v=xy(s["ball_direction"]);me=xy(s["ours"][n])
                    aim=direction((b[0]+v[0]*2,b[1]+v[1]*2),me)
                    outcomes={}
                    for k in dict.fromkeys((row["reply"],aim,"t","s","h","6","4","5")):
                        env.set_state(snap);a=s;rec=False
                        for j in range(i,event["tick"]+40):
                            button=k if i==j else rows[j]["reply"]
                            nxt=env.step(buttons[button])[0][0];a=state(nxt,12,fs)
                            if k==row["reply"]:assert a==rows[j+1]["state"]
                            if j>=event["tick"] and a["possession"][0]==0 and a["possession"][1]!=0:rec=True
                        outcomes[k]=dict(ga=a["score"][1]-s["score"][1],gf=a["score"][0]-s["score"][0],outfield_regain=rec)
                    env.set_state(snap)
                    records.append(dict(seed=seed,tick=event["tick"],delta=delta,first=row["reply"],intercept_key=aim,outcomes=outcomes))
                obs=env.step(idx[row["action"]])[0][0]
        finally:env.close()
    return records

def main():
    audit=json.loads((OUT/"audit.json").read_text());short=[c for c in audit["cases"] if c["duration"]<=3]
    paths=sources()+[p for stamp in ("20261202T095958104684Z","20261202T100026061710Z") for p in (ROOT/"runs/staged-reliability/medium"/stamp).glob("match-*.json")]
    groups={c["seed"]:[e for e in short if e["seed"]==c["seed"]] for c in short}
    jobs=[(p,groups[int(p.stem.split("-")[-1])]) for p in paths if int(p.stem.split("-")[-1]) in groups]
    with ProcessPoolExecutor(max_workers=3) as pool:r=[c for a in pool.map(case,jobs) for c in a]
    causal=[c for c in r if c["outcomes"][c["first"]]["ga"] and any(o["ga"]==0 for o in c["outcomes"].values())]
    save(OUT/"paired-buttons.json",dict(method="Hold every subsequent button identical to its match trace. This isolates the physical effect of the first button, including changes that make later buttons inappropriate.",events=len(short),slots=len(r),preventable=[(c["seed"],c["tick"],c["delta"],[k for k,v in c["outcomes"].items() if not v["ga"]]) for c in causal],records=r))
    print(len(short),len(causal),[(c["seed"],c["tick"],c["delta"]) for c in causal],flush=True)

if __name__=="__main__":main()
