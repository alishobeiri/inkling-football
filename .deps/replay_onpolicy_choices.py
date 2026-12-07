"""Branch from Inkling's own positions, then use the same hosted policy on both paths through full time."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from choice_context import messages
from evaluate_inkling import simulator_slot,SCENARIO
from football_loop import football,state
from match_store import digest,load_match,save
from player_context import ACTION_KEYS
from sampling_protocol import policy_id

SOURCE=ROOT/"runs/tinker-imitation/goal-tuned-pair-distillation"
OUT=SOURCE/"on-policy-outcomes"


def play(seed,verify=False):
    path=OUT/f"seed-{seed}.json"
    if path.exists() and not verify:
        return
    frozen=json.loads((OUT/"responses.json").read_text())
    contents=(SOURCE/"features.json").read_text()
    assert digest(contents)==frozen["feature_digest"]
    checkpoint=(SOURCE/"sampler-checkpoint.txt").read_text().strip()
    assert policy_id(checkpoint,frozen["system"])==frozen["policy"]
    game=dict(view=12,features=json.loads(contents),system_prompt=frozen["system"])
    trace=load_match(SOURCE/"trained"/f"match-{seed}.json") if verify else None
    rng=random.Random(854464+seed)
    windows=[x+rng.randint(-70,70) for x in (250,700,1150,1650,2100,2550)]
    samples=[];scores=[]
    def choose(s,h):
        game["decisions"]=h+[dict(state=s)]
        prompt=messages(game,len(h))[-1]["content"]
        return frozen["keys"][prompt],frozen["pairs"][prompt],prompt
    def advance(s,h,k):
        batch,_,done,_=env.step(ACTION_KEYS.index(k))
        h=(h+[dict(state=dict(score=s["score"]),reply=k)])[-4:]
        return state(batch[0],12,game["features"]),h,done
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            s=state(env.reset()[0],12,game["features"]);h=[]
            for i in range(3001):
                key,pair,prompt=choose(s,h);scores.append(s["score"])
                if verify:
                    row=trace["decisions"][i]
                    assert row["frame"]==i and row["state"]==s and row["reply"]==key
                if windows and i>windows[0]+240:
                    windows.pop(0)
                if (not verify and windows and i>=windows[0] and s["mode"]=="normal"
                        and (abs(s["ball"][0])>.42 or i-windows[0]>=145)):
                    windows.pop(0)
                    snap=env.get_state()
                    outcomes={}
                    for first in pair:
                        if first==key:
                            continue
                        env.set_state(snap)
                        cur,hist=s,h.copy()
                        early=None
                        for j in range(i,3001):
                            action=first if j==i else choose(cur,hist)[0]
                            cur,hist,done=advance(cur,hist,action)
                            if j+1==min(i+150,3001):
                                early=cur["score"]
                            assert done==(j==3000)
                        outcomes[first]=dict(near=early,final=cur["score"])
                    env.set_state(snap)
                    samples.append(dict(frame=i,prompt=prompt,score=s["score"],usual=key,pair=pair,
                         phase="own" if s["possession"][0]==0 else "opponent" if s["possession"][0]==1 else "loose",
                         ball=s["ball"][:2],alternatives=outcomes))
                s,h,done=advance(s,h,key)
                assert done==(i==3000)
            scores.append(s["score"])
            if verify:
                assert s==trace["final_state"] and len(trace["decisions"])==3001
                save(OUT/"same-policy-verification.json",dict(seed=seed,score=s["score"],verified_decisions=3001))
            else:
                for case in samples:
                    case["alternatives"][case["usual"]]=dict(near=scores[min(case["frame"]+150,3001)],final=s["score"])
                save(path,dict(seed=seed,score=s["score"],cases=samples,policy=frozen["policy"]))
        finally:env.close()
    print(seed,s["score"],len(samples),flush=True)


if __name__=="__main__":
    train=list(range(4901,4949));valid=list(range(4949,4973))
    save(OUT/"design.json",dict(training=train,validation=valid,positions_per_match=6,
         reward="Full-time goals for, goals against, win and clean win; also retain matched score 150 ticks later.",
         policy="One real hosted response per exact prompt. Both branches use the identical frozen checkpoint after their first button.",
         selection="Six time windows per match, jittered by seed. Select observed attacking or defensive third, then any open-play position."))
    play(1702,verify=True)
    order=[s for i,v in enumerate(valid) for s in (*train[2*i:2*i+2],v)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(play,order))
