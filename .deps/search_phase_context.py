"""Compare when to show field geometry or ranked controls, using only replies from the same tuned Inkling."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate_inkling import simulator_slot,SCENARIO
from field_context_phases import messages,phase
from football_loop import football,state
from match_analysis import score_totals
from match_store import load_match,save
from player_context import ACTION_KEYS
from sampling_protocol import policy_id

SOURCE=ROOT/"runs/tinker-imitation/goal-tuned-pair-distillation"
BASE=ROOT/"runs/tinker-imitation/scout-corrected-goal-search"
OUT=SOURCE/"phase-context-search"
GROUPS=("restarts and goalkeeper","central threat near our goal","defending in our half","pressing in their half",
        "playing out of defense","midfield possession","attacking third","off-ball support")
ALL=(1<<len(GROUPS))-1


def setup(mask):
    cfg=json.loads((SOURCE/"features.json").read_text()) | json.loads((BASE/"features.json").read_text())
    field=json.loads((SOURCE/"on-policy-outcomes/responses.json").read_text())
    ranked=json.loads((OUT/"ranked-responses.json").read_text())
    cp=(SOURCE/"sampler-checkpoint.txt").read_text().strip()
    for record in (field,ranked):
        assert policy_id(cp,record["system"])==record["policy"]
    cfg["field_context_phases"]=dict(geometry_system=field["system"],use_geometry=[g for i,g in enumerate(GROUPS) if mask>>i&1])
    game=dict(features=cfg,view=12,system_prompt=ranked["system"])
    return game,{r["system"]:r["keys"] for r in (ranked,field)}


def play(job):
    seed,mask,verify=job
    folder=OUT/f"set-{mask}";folder.mkdir(exist_ok=True)
    path=folder/f"seed-{seed}.json"
    if path.exists() and not verify:
        return json.loads(path.read_text())["score"]
    game,answers=setup(mask)
    trace=load_match(SOURCE/"trained"/f"match-{seed}.json") if verify else None
    hist=[];counts={g:0 for g in GROUPS}
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            obs=env.reset()[0]
            for i in range(3001):
                s=state(obs,12,game["features"])
                game["decisions"]=hist+[dict(state=s)]
                system,prompt=messages(game,len(hist))
                key=answers[system["content"]][prompt["content"]]
                if trace:
                    assert s==trace["decisions"][i]["state"] and key==trace["decisions"][i]["reply"]
                counts[phase(s)]+=1
                hist=(hist+[dict(state=dict(score=s["score"]),reply=key)])[-4:]
                new,_,done,_=env.step(ACTION_KEYS.index(key));obs=new[0]
                assert done==(i==3000)
        finally:env.close()
    score=list(map(int,obs["score"]))
    if trace:
        assert score==trace["score"]
    save(path,dict(seed=seed,score=score,geometry_in=game["features"]["field_context_phases"]["use_geometry"],
                   decisions_per_phase=counts,verified_against_archived_game=verify))
    return score


def quality(t):
    return t["clean_wins"],-t["goals_against"],t["wins"],t["goals_for"]


if __name__=="__main__":
    groups=range(len(GROUPS))
    rounds=[list(range(5001,5011)),list(range(5011,5025)),list(range(5025,5049))]
    save(OUT/"design.json",dict(rounds=rounds,groups=GROUPS,objective="Clean wins, then fewer goals conceded, wins, then goals scored.",
         source="Every decision is the hosted tuned model's exact response to one of its two prompt formats.",
         selection="Each phase alone, all, and none in round one. Compare the two best individual phases and their union in round two. Confirm one frozen finalist on 24 new matches."))
    play((1702,ALL,True))
    masks=[0,ALL,*[1<<i for i in groups]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for ix,seeds in enumerate(rounds):
            jobs=[(seed,m,False) for seed in seeds for m in masks]
            played=list(pool.map(play,jobs))
            rows={m:score_totals([s for (_,test,_),s in zip(jobs,played) if test==m]) for m in masks}
            save(OUT/f"round-{ix+1}.json",rows)
            print("Context round",ix+1,rows,flush=True)
            if ix==0:
                best=sorted((1<<i for i in groups),key=lambda m:quality(rows[m]),reverse=True)[:2]
                masks=list(dict.fromkeys((0,ALL,*best,best[0]|best[1])))
            elif ix==1:
                finalist=max((m for m in masks if m!=0),key=lambda m:quality(rows[m]))
                masks=[0,finalist]
    if quality(rows[finalist])>quality(rows[0]):
        game,_=setup(finalist)
        chosen=SOURCE/"frozen-phase-context"
        chosen.mkdir(exist_ok=True)
        save(chosen/"features.json",game["features"])
        shutil.copyfile(BASE/"tactics.txt",chosen/"tactics.txt")
        shutil.copyfile(SOURCE/"sampler-checkpoint.txt",chosen/"sampler-checkpoint.txt")
