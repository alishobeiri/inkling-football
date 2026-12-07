"""Record the teacher's complete observed recovery, including aim and subsequent controlled player."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor

from branch_runner_or_carrier import SCENARIO
from evaluate_inkling import simulator_slot
from inspect_reference_regains import OUT as PROJECT
from match_store import load_match,save
from phase_controls import keys_for,native_controls,options
from player_context import ACTION_KEYS
from replay_reference_regain import reference_points
from replay_reference_sequence import predictor,next_reference
from test_central_regain import OUT as CENTRAL,BASE

OUT=PROJECT/"sequences"


def collect(path,stage):
    from football_loop import football,state
    output=OUT/stage/path.name.replace("match-","seed-")
    if output.exists():
        return
    g=load_match(path)
    rows,fs,seed=g["decisions"],g["features"],g["seed"]
    points=reference_points(g,stage)
    result=[]
    if points:
        names,ids,_=native_controls(*options(fs))
        keys=keys_for(*options(fs))
        with simulator_slot(),predictor() as predict:
            env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
                game_engine_random_seed=seed,episode_number=seed%2,action_set=names,
                render_resolution_x=960,render_resolution_y=540))
            try:
                raw=env.reset()[0]
                memory=deque(maxlen=8)
                previous=0
                for i,row in enumerate(rows):
                    memory.append((raw,previous))
                    if i in points:
                        snap=env.get_state()
                        states=[state(raw,12,fs)]
                        assert states[0]==row["state"]
                        recent=memory.copy()
                        reserved=None
                        moves=[]
                        f=points[i]
                        for h in range(25):
                            key,reserved=next_reference("receiver",states,f,recent,reserved,predict)
                            if key is None:
                                break
                            moves.append(dict(state=states[-1],reply=key))
                            batch,_,done,_=env.step(ids[keys[key]])
                            assert not done
                            recent.append((batch[0],ACTION_KEYS.index(key)))
                            states.append(state(batch[0],12,fs))
                        assert moves and moves[0]["reply"]==f["key"]
                        result.append(dict(tick=i,prior=rows[max(0,i-4):i],moves=moves))
                        env.set_state(snap)
                    previous=ACTION_KEYS.index(row["reply"]) if row["reply"] in ACTION_KEYS else None
                    raw=env.step(ids[row["action"]])[0][0]
                assert state(raw,12,fs)==g["final_state"]
            finally:
                env.close()
    save(output,dict(seed=seed,records=result))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    stages=dict(development=sorted((CENTRAL/"development/regular").glob("match-*.json")),confirmation=sorted(BASE.glob("match-*.json")))
    save(OUT/"design.json",dict(seeds={k:[p.stem for p in v] for k,v in stages.items()},method=(
         "Store the pre-action native observations and corresponding teacher buttons during the exact "
         "continuous through-reception forks. Use four prior decisions for movement history. Keep complete "
         "games in separate development and confirmation pools. No post-action information is a model input.")))
    for stage,paths in stages.items():
        (OUT/stage).mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=3) as pool:
            jobs=[pool.submit(collect,p,stage) for p in paths]
            for j in jobs:
                j.result()
        print(stage,len(paths),flush=True)
