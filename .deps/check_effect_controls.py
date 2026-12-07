"""Benchmark two transparent non-Inkling controls on the same fixed-order action descriptions."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import re
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from action_effect_context import messages
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_analysis import score_totals
from match_store import save
from player_context import ACTION_KEYS

ROOT_RUN=ROOT/"runs/tinker-imitation/action-effects"
OUT=ROOT_RUN/"controls"
FIRST=re.compile(r"(?:^| )([1-9plhsrxRtdD])=")


def play(job):
    seed,mode=job
    target=OUT/mode/f"seed-{seed}.json"
    if target.exists():return json.loads(target.read_text())["score"]
    cfg=json.loads((ROOT_RUN/"features.json").read_text())
    dist=json.loads((ROOT_RUN/"distributions.json").read_text())["train"] if mode=="teacher-lookup" else {}
    lookup={text:max(ACTION_KEYS,key=lambda k:labels.get(k,0)) for text,labels in dist.items()}
    game=dict(features=cfg,system_prompt="",view=12);h=[];seen=0
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            raw=env.reset()[0]
            for t in range(3001):
                s=state(raw,12,cfg);game["decisions"]=h+[dict(state=s)]
                text=messages(game,len(h))[-1]["content"]
                first,second=FIRST.findall(text)
                assert ACTION_KEYS.index(first)<ACTION_KEYS.index(second)
                seen+=int(text in lookup)
                k=lookup.get(text,first)
                h=(h+[dict(state=dict(score=s["score"]),reply=k)])[-4:]
                nxt,_,done,_=env.step(ACTION_KEYS.index(k));raw=nxt[0]
                assert done==(t==3000)
        finally:env.close()
    score=list(map(int,raw["score"]))
    save(target,dict(seed=seed,score=score,frames=3001,matched_training_prompt=seen,controller=mode))
    return score


if __name__=="__main__":
    design=json.loads((ROOT_RUN/"full-matches/match-design.json").read_text())
    modes=("first-listed","teacher-lookup")
    for mode in modes:(OUT/mode).mkdir(parents=True,exist_ok=True)
    jobs=[(s,k) for s in design["seeds"] for k in modes]
    with ProcessPoolExecutor(max_workers=4) as pool:played=list(pool.map(play,jobs))
    result={k:score_totals([v for (_,kind),v in zip(jobs,played) if kind==k]) for k in modes}
    save(OUT/"results.json",dict(seeds=design["seeds"],controllers=result,
        interpretation="Diagnostic controls. First listed always uses the first of the fixed-order choices. The lookup uses the most common demonstrated key for identical training prompts and otherwise the first listed. Neither policy is Inkling."))
    print(result,flush=True)
