"""At a flagged pass, replay the original, a protected touch, and a pass to clear support."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import sys

from branch_box_approach import CACHE,PARENT,ROOT,SCENARIO,groups
from branch_return_run import collect
from evaluate_inkling import DecisionCache,simulator_slot
from fit_pass_counter_risk import OUT as PROJECT,consequence
from match_store import load_match,save
from phase_controls import keys_for,native_controls,options
from player_context import messages_at
from protected_pass import evidence,next_button
from sampling_protocol import policy_id

OUT=PROJECT/"same-position"
MODES=("original","turn","support")
SPAN=140


def engine(path,group):
    from football_loop import football,state
    g=load_match(path)
    rows,fs,seed=g["decisions"],g["features"],g["seed"]
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    assert cp==(PARENT/"sampler-checkpoint.txt").read_text().strip()
    cfg=json.loads((PROJECT/"calibration.json").read_text())["config"]
    names,ids,_=native_controls(*options(fs))
    keys=keys_for(*options(fs))
    points={}
    halves=set()
    for i,r in enumerate(rows[:-SPAN]):
        half=i//1500
        if half in halves or any(abs(i-t)<SPAN for t in points):
            continue
        info=evidence(rows,i,r["reply"],cfg)
        if info:
            points[i]=info
            halves.add(half)
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=4096)
    def choose(system,prompt):
        q=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),prompt)).fetchone()
        if q:
            return json.loads(q[0])["key"]
        print(json.dumps([system,prompt]),flush=True)
        return json.loads(input())
    cases=[]
    if points:
        with simulator_slot():
            env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
                game_engine_random_seed=seed,episode_number=seed%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
            try:
                obs=env.reset()[0]
                for i,r in enumerate(rows):
                    if i in points:
                        initial=state(obs,12,fs)
                        assert initial==r["state"]
                        snap=env.get_state()
                        info=points[i]
                        outcomes={}
                        for mode in MODES:
                            env.set_state(snap)
                            hist=rows[max(0,i-90):i].copy()
                            start=len(hist)
                            s=initial
                            kick=None
                            live=True
                            changed=False
                            for j in range(SPAN):
                                prev=hist[-1]["state"] if hist else None
                                hist.append(dict(state=s,frame=i+j))
                                if mode=="original":
                                    key=rows[i+j]["reply"]
                                else:
                                    key=next_button(mode,s,prev,initial,info,j,kick) if live else None
                                    if key is None:
                                        live=False
                                        a,b=messages_at(dict(g,decisions=hist),len(hist)-1)
                                        key=choose(a["content"],b["content"])
                                    elif key=="p" and kick is None:
                                        kick=j
                                    if not changed:
                                        assert s==rows[i+j]["state"]
                                        changed=key!=rows[i+j]["reply"]
                                hist[-1].update(reply=key,action=keys[key])
                                raw,_,done,_=env.step(ids[keys[key]])
                                assert not done
                                s=state(raw[0],12,fs)
                                if mode=="original":
                                    assert s==rows[i+j+1]["state"]
                            hist.append(dict(state=s))
                            lost,dangerous,created,_,_,completed=consequence(hist,start)
                            outcomes[mode]=dict(gf=s["score"][0]-initial["score"][0],ga=s["score"][1]-initial["score"][1],
                                lost=lost,dangerous=dangerous,created=created,completed=completed,changed=changed)
                        env.set_state(snap)
                        cases.append(dict(seed=seed,tick=i,**info,outcomes=outcomes))
                    obs=env.step(ids[r["action"]])[0][0]
                assert state(obs,12,fs)==g["final_state"]
            finally:
                env.close()
    db.close()
    save(OUT/group/path.name.replace("match-","seed-"),dict(records=cases))


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    sets=groups()
    assert json.loads((PROJECT/"calibration.json").read_text())["usable"]
    save(OUT/"design.json",dict(sets={k:[p.name for p in v] for k,v in sets.items()},method=
         "Use the first flagged pass actually requested in each half, separated by at least 14 seconds. "
         "Replay the exact position with a short protected turn, a ground pass toward an onside support player, "
         "and the original play. Stop a pass setup if its lane closes. Compare the next possession, a box "
         "entry on that attack, and both goals over 14 seconds. Select a response only if it prevents dangerous "
         "counters with no regression in either goal total, then repeat the same test on 60 reserved fixtures."))
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    modes=list(MODES)
    try:
        for stage,paths in sets.items():
            records=collect(paths,stage,cache,OUT,__file__)
            agg={m:Counter() for m in modes}
            for r in records:
                for m in modes:
                    agg[m].update(r["outcomes"][m],cases=1)
            save(OUT/(stage+".json"),agg)
            print(stage,agg,flush=True)
            base=agg["original"]
            allowed=[m for m in modes[1:] if (v:=agg[m])["changed"]>0 and v["dangerous"]<base["dangerous"]
                     and v["gf"]>=base["gf"] and v["ga"]<=base["ga"]]
            if not allowed:
                save(OUT/"decision.json",dict(stopped=stage))
                return
            best=max(allowed,key=lambda m:(-agg[m]["ga"],agg[m]["gf"],-agg[m]["dangerous"]))
            modes=["original",best]
        save(OUT/"decision.json",dict(advance=True,mode=best))
    finally:
        cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
