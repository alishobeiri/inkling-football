"""Measure a pass's marginal goal difference from matched native game states."""
from functools import lru_cache
from pathlib import Path
from random import Random
import json
import sqlite3
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache,simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from fit_outlet_continuation import OUT as PARENT
from match_store import load_match,save
from replay_outlet_afterstates import files,form_sample
from sampling_protocol import policy_id

OUT=PARENT/"matched-returns"


def plan(g):
    # Leave the full 30 seconds available and choose before looking at goals or outcomes.
    partial=dict(g,decisions=g["decisions"][:-200])
    return form_sample(partial)


def engine(path,stage,*,destination=OUT,full_pair=None):
    from football_loop import state
    from protect_lead_pass import decide
    g=load_match(path); fs=g["features"];rs=g["decisions"]
    if "passing_target_comparison" in fs:
        from passing_target_comparison import decide
    jobs=plan(g);cases=[]
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    @lru_cache(maxsize=16384)
    def get(system,text):
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        if hit:return json.loads(hit[0])["key"]
        print(json.dumps([system,text]),flush=True);return json.loads(input())
    def choose(pair):return get(pair[0]["content"],pair[1]["content"])
    with simulator_slot():
        env,keys,ids=setup(g,path)
        try:
            for start,opts in jobs.items():
                raw=env.reset()[0]
                for r in rs[:start]:raw=env.step(ids[r["action"]])[0][0]
                initial=state(raw,12,fs);assert initial==rs[start]["state"]
                snapshot=env.get_state()
                alternative=Random(g["seed"]+691).randrange(1,len(opts))
                results=[]
                for index,opt in enumerate(opts):
                    finish_pair = stage in ("fresh","roles_new") if full_pair is None else full_pair
                    full = finish_pair and index in (0,alternative)
                    # A new engine also resets the Gym wrappers' terminal state.
                    trial,_,_=setup(g,path)
                    try:
                        trial.reset();trial.set_state(snapshot)
                        assert state(trial.unwrapped.observation()[0],12,fs)==initial
                        hist=rs[:start].copy();s=initial;manual=True;goals=[];buttons=[];check={}
                        end=len(rs) if full else start+300
                        for j in range(start,end):
                            age=j-start
                            hist.append(dict(frame=j,state=s))
                            manual=(manual and age<16 and s["possession"]==initial["possession"]
                                    and s["active"]==initial["active"] and s["mode"]=="normal")
                            button=(opt["kick"] if age==1 else opt["aim"]) if manual else decide(dict(g,decisions=hist),j,choose)
                            hist[-1].update(reply=button,action=keys[button]);buttons.append(button)
                            obs,_,done,_=trial.step(ids[keys[button]])
                            after=state(obs[0],12,fs)
                            if after["score"]!=s["score"]:goals.append([age+1,int(after["score"][1]>s["score"][1])])
                            s=after
                            if age+1 in (100,300) or done:
                                check[str(age+1)]=state_hash(s)
                            if done:
                                assert j==len(rs)-1
                                break
                        assert len(buttons)==end-start and (not full or done)
                        def score(h):
                            return [sum(t<=h and team==k for t,team in goals) for k in (0,1)]
                        results.append(dict(**opt,ten=score(100),thirty=score(300),final=score(len(buttons)) if full else None,
                            events=goals,buttons="".join(buttons),checks=check))
                        assert score(len(buttons))==[s["score"][k]-initial["score"][k] for k in (0,1)]
                    finally:trial.close()
                cases.append(dict(seed=g["seed"],tick=start,initial_score=initial["score"],x=round(initial["ball"][0],4),
                                  clock_left=len(rs)-start,keeper=initial["active"]==0,
                                  reference=0,full_comparison=alternative,arms=results))
        finally:env.close();db.close()
    save(destination/stage/path.name.replace("match-","seed-"),dict(records=cases))


def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(reference="Short ground pass toward the nearest eligible predicted receiver. Restore the identical native start state for each option, aim then request the pass, hold its direction until release while in control, then resume the same hosted player. Record ALL goals, including those after restarts.",
          training=["training_early","training_later","development","confirmation","test_new"],test="fresh",
          sample="One prospectively sampled position per match with at least 30 simulation seconds left. Compare short/long ground/lob on two headings at ten and thirty seconds. In the 40 new matches also finish the reference and one uniformly randomly preselected alternative through the final whistle. Report paired uncertainty by match."))
    ps=files(stage);cache=DecisionCache(CACHE,"",(ps[0].parent/"sampler-checkpoint.txt").read_text().strip())
    try:cases=collect(ps,stage,cache,OUT,__file__)
    finally:cache.db.close()
    print("paired returns",stage,len(cases),sum(len(r["arms"]) for r in cases),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="--engine":engine(Path(sys.argv[2]),sys.argv[3])
    else:
        for stage in sys.argv[1:]:run(stage)
