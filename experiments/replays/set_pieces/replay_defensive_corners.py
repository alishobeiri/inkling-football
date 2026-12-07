"""Measure matched corner defenses from the restart, with the real tuned Inkling playing the continuation."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from corner_defense import proposal
from demonstration_scout import messages
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_store import save
from phase_controls import keys_for,native_controls
from sampling_protocol import policy_id

PAIR=ROOT/"runs/tinker-imitation/goal-tuned-pair-distillation"
BASE=ROOT/"runs/tinker-imitation/scout-corrected-goal-search"
OUT=PAIR/"defending-corners"
PLAYS=("base","hold_shape","near_post","mark_runner","meet_delivery","claim")
HORIZON=100


def play(seed):
    path=OUT/f"seed-{seed}.json"
    if path.exists():
        return
    ranked=json.loads((PAIR/"phase-context-search/ranked-responses.json").read_text())
    assert ranked["policy"]==policy_id((PAIR/"sampler-checkpoint.txt").read_text().strip(),ranked["system"])
    cfg=json.loads((BASE/"features.json").read_text());cfg["keeper_rush"]={}
    game=dict(view=12,features=cfg,system_prompt=ranked["system"])
    controls,indices,_=native_controls(False,False,True)
    native={k:indices[a] for k,a in keys_for(False,False,True).items()}
    def ordinary(s,h):
        game["decisions"]=h+[dict(state=s)]
        prompt=messages(game,len(h))[-1]["content"]
        return ranked["keys"][prompt]
    def advance(s,h,k):
        batch,_,done,_=env.step(native[k])
        return state(batch[0],12,cfg),(h+[dict(state=dict(score=s["score"]),reply=k)])[-4:],done
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":controls,
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            s=state(env.reset()[0],12,cfg);h=[];prior=None;cases=[];sequence=[]
            for i in range(3001):
                sequence.append(s["score"])
                if s["mode"]=="corner" and prior!="corner" and s["ball"][0]<0 and i<3000-HORIZON:
                    side=1 if s["ball"][1]>0 else -1
                    snap=env.get_state();outcomes={}
                    for variant in PLAYS:
                        env.set_state(snap);cur=s;hist=h.copy();recover=None;active=True
                        for j in range(HORIZON):
                            active &= (cur["mode"] in ("normal","corner") and cur["ball"][0]<-.61
                                       and cur["possession"][0]!=0 and cur["score"]==s["score"] and j<30)
                            key=None
                            if variant=="claim" and "keeper_rush" in cur["sticky"] and (not active or j>=22):
                                key="G"
                            elif variant!="base" and active and cur["active"]!=0 and (variant!="claim" or j<22):
                                key=proposal(cur,variant,side)
                            cur,hist,done=advance(cur,hist,key or ordinary(cur,hist))
                            assert not done
                            if recover is None and cur["possession"][0]==0:
                                recover=j+1
                        outcomes[variant]=dict(score=cur["score"],recovery_tick=recover)
                    env.set_state(snap)
                    cases.append(dict(frame=i,score=s["score"],side=side,outcomes=outcomes))
                prior=s["mode"]
                s,h,done=advance(s,h,ordinary(s,h));assert done==(i==3000)
            assert all(c["outcomes"]["base"]["score"]==sequence[c["frame"]+HORIZON] for c in cases)
        finally:env.close()
    save(path,dict(seed=seed,score=s["score"],cases=cases,policy=ranked["policy"]))
    print(seed,len(cases),flush=True)


if __name__=="__main__":
    train=list(range(5201,5281));valid=list(range(5281,5321))
    OUT.mkdir(exist_ok=True)
    save(OUT/"design.json",dict(training=train,validation=valid,actions=PLAYS,horizon=HORIZON,
         selection="Every opponent corner with 100 ticks left. Compare from identical native engine snapshots.",
         objective="Fewer opponent goals, then more goals scored. Choose the plan on training seeds and compare on held-out games."))
    order=[x for i,v in enumerate(valid) for x in (*train[2*i:2*i+2],v)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(play,order))
