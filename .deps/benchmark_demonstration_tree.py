"""Measure the full-game ceiling of the modal-action lookup before fitting Inkling to its descriptions."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from demonstration_context import leaf, measurements
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_store import save
from player_context import ACTION_KEYS


def play(task):
    folder,seed=task
    out=folder/"diagnostic"/f"seed-{seed}.json"
    if out.exists():
        return
    cfg=json.loads((folder/"features.json").read_text())
    measure=measurements
    if "demonstration_context" in cfg or "football_bearings" in cfg:
        tree=cfg.get("demonstration_context") or cfg["football_bearings"]
        if "football_bearings" in cfg:
            from bearing_context import bearings
            def measure(s,history):
                return bearings(measurements(s,history))
        counts=json.loads((folder/"leaf-audit.json").read_text())["training"]
        policy={int(n):max(rows,key=rows.get) for n,rows in counts.items()}
        def choose(f):
            return policy[leaf(f,tree)]
    elif "unordered_choices" in cfg:
        from choice_context import description
        from demonstration_scout import scores,weights
        import numpy as np
        menus=cfg["unordered_choices"];info=menus["scout"]
        params=weights(info["path"],info["sha256"])
        modal=json.loads((folder/"modal.json").read_text())
        def choose(f):
            pair="".join(ACTION_KEYS[i] for i in sorted(np.argsort(-scores(f,params))[:2]))
            tree=menus["trees"].get(pair)
            facts=tree["descriptions"][str(leaf(f,tree))] if tree else "Use the better play for the current touch."
            return modal.get(description(pair,facts),pair[0])
    else:
        from demonstration_scout import scores,weights
        info=cfg["demonstration_scout"]
        if info.get("geometry")=="team_motion":
            from team_motion import observe as measure
        params=weights(info["path"],info["sha256"])
        def choose(f):
            return ACTION_KEYS[int(scores(f,params).argmax())]
    h=[]
    actions=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            obs=env.reset()[0]
            for tick in range(3001):
                s=state(obs,12,cfg)
                key=choose(measure(s,h))
                h=(h+[dict(state=s,reply=key)])[-4:]
                action=ACTION_KEYS.index(key)
                actions.append(action)
                batch,_,done,_=env.step(action)
                obs=batch[0]
                assert done==(tick==3000)
        finally:
            env.close()
    score=list(map(int,obs["score"]))
    save(out,dict(agent="offline action estimator (diagnostic)",seed=seed,actions=actions,score=score,frames=len(actions)))
    print(folder.name,seed,score,flush=True)


if __name__=="__main__":
    jobs=[]
    for name in sys.argv[1:]:
        f=ROOT/"runs/tinker-imitation"/name
        (f/"diagnostic").mkdir(exist_ok=True)
        jobs.extend((f,s) for s in range(3121,3129))
    with ProcessPoolExecutor(max_workers=5) as pool:
        list(pool.map(play,jobs))
