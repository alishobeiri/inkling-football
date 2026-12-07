"""Compare winning the long goal kick with immediately laying it off to a teammate."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import sys

from audit_running_balls import fixtures
from branch_box_approach import CACHE,PARENT,ROOT,SCENARIO,groups
from branch_return_run import collect
from evaluate_inkling import DecisionCache,simulator_slot
from fit_goal_kick_landing import OUT as PROJECT
from goal_kick_outlet import opportunity
from match_store import load_match,save
from passing_targets import held_key
from phase_controls import keys_for,native_controls,options
from player_context import messages_at
from sampling_protocol import policy_id

OUT=PROJECT/"aerial-layoff"
HORIZON=120


def engine(path,group):
    from football_loop import football,state
    g=load_match(path)
    rows,fs,seed=g["decisions"],g["features"],g["seed"]
    config=json.loads((PROJECT/"calibration.json").read_text())["config"]
    checkpoint=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    assert checkpoint==(PARENT/"sampler-checkpoint.txt").read_text().strip()
    name,ids,_=native_controls(*options(fs))
    keys=keys_for(*options(fs))
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=2048)
    def choose(a,b):
        q=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(checkpoint,a),b)).fetchone()
        if q:
            return json.loads(q[0])["key"]
        print(json.dumps([a,b]),flush=True)
        return json.loads(input())
    openings={}
    last=None
    for i in range(1,len(rows)-HORIZON):
        v=opportunity(rows,i,config)
        if v and v["launch"]!=last:
            openings[i]=v
            last=v["launch"]
    cases=[]
    if openings:
        with simulator_slot():
            env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
                game_engine_random_seed=seed,episode_number=seed%2,action_set=name,render_resolution_x=960,render_resolution_y=540))
            try:
                raw=env.reset()[0]
                for i,row in enumerate(rows):
                    if i in openings:
                        initial=state(raw,12,fs)
                        assert initial==row["state"]
                        info=openings[i]
                        snap=env.get_state()
                        outcomes={}
                        for mode in ("usual","kick_then_aim","aim_then_kick"):
                            env.set_state(snap)
                            s=initial
                            hist=rows[max(0,i-90):i].copy()
                            sent=None
                            live=True
                            first=None
                            secured=False
                            receiver=None
                            lost=False
                            hold=0
                            for j in range(HORIZON):
                                if mode=="usual":
                                    k=rows[i+j]["reply"]
                                else:
                                    hist.append(dict(frame=i+j,state=s))
                                    k=None
                                    if (s["score"]!=initial["score"] or s["mode"]!="normal" or s["active"]!=initial["active"]
                                            or s["possession"][0]==1 or s["possession"][0]==0 and s["possession"][1]!=initial["active"]):
                                        live=False
                                    if live:
                                        if mode=="aim_then_kick" and j==0 and held_key(s)!=info["head"]:
                                            k=info["head"]
                                        elif sent is None:
                                            sent,k=j,"p"
                                        elif j-sent<=6:
                                            k="5" if held_key(s)==info["head"] else info["head"]
                                    if k is None:
                                        a,b=messages_at(dict(g,decisions=hist),len(hist)-1)
                                        k=choose(a["content"],b["content"])
                                    hist[-1].update(reply=k,action=keys[k])
                                batch,_,done,_=env.step(ids[keys[k]])
                                assert not done
                                s=state(batch[0],12,fs)
                                if mode=="usual":
                                    assert s==rows[i+j+1]["state"]
                                if j<45 and not lost and not secured:
                                    if s["score"]!=initial["score"] or s["mode"]!="normal":
                                        lost=True
                                    side,shirt=s["possession"]
                                    if first is None and side!=-1 and not lost:
                                        first=side
                                    if side==1:
                                        lost=True
                                    elif not lost:
                                        hold=hold+1 if side==0 else 0
                                        if side==0 and shirt!=initial["active"]:
                                            receiver=shirt
                                        secured=hold>=10 or receiver is not None
                            outcomes[mode]=dict(gf=s["score"][0]-initial["score"][0],ga=s["score"][1]-initial["score"][1],
                                first=first,secured=secured,target=receiver==info["receiver"])
                        env.set_state(snap)
                        cases.append(dict(seed=seed,tick=i,**info,outcomes=outcomes))
                    raw=env.step(ids[row["action"]])[0][0]
                assert state(raw,12,fs)==g["final_state"]
            finally:
                env.close()
    db.close()
    save(OUT/group/path.name.replace("match-","seed-"),dict(records=cases))


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    # The development and confirmation goal-kick prompts use unique seeds outside these archives.
    actual=[p for stage in ("development","confirmation") for p in sorted((PROJECT/"full-matches"/stage/"meet").glob("match-*.json"))]
    assert len(actual)==60
    parts=dict(train=fixtures(),test=actual+groups()["test"])
    assert len({p.name for v in parts.values() for p in v})==280
    save(OUT/"design.json",dict(sets={g:[p.name for p in v] for g,v in parts.items()},method=
         "One close, descending goal-kick contest with an onside outlet per flight. Compare ordinary play, "
         "requesting a short layoff then aiming, and facing the target before requesting the layoff. Measure "
         "first possession, control retained for ten ticks or a teammate reached before any opposing touch, "
         "and both goal totals over twelve seconds. Require more secure balls, at least as many intended "
         "receivers and a strict improvement in goals without a regression in either goal total. Confirm "
         "once, including sixty actual full matches played with the landing prompt."))
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    modes=["kick_then_aim","aim_then_kick"]
    try:
        for stage,paths in parts.items():
            data=collect(paths,stage,cache,OUT,__file__)
            totals={}
            for m in ("usual",*modes):
                totals[m]=Counter(cases=len(data))
                for r in data:
                    o=r["outcomes"][m]
                    totals[m].update(gf=o["gf"],ga=o["ga"],secured=o["secured"],target=o["target"],first_ours=o["first"]==0)
            save(OUT/(stage+".json"),totals)
            print(stage,totals,flush=True)
            b=totals["usual"]
            good=[m for m in modes if (v:=totals[m])["secured"]>b["secured"] and v["target"]>=b["target"]
                  and v["gf"]>=b["gf"] and v["ga"]<=b["ga"] and (v["gf"]>b["gf"] or v["ga"]<b["ga"])]
            if not good:
                save(OUT/"decision.json",dict(stopped=stage))
                return
            best=max(good,key=lambda m:(-totals[m]["ga"],totals[m]["gf"],totals[m]["secured"]))
            modes=[best]
        save(OUT/"decision.json",dict(advance=True,mode=best))
    finally:
        cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
