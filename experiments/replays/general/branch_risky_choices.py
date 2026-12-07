"""Replay alternative native buttons before conceded goals and in similarly risky attacks that were stopped."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import random
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from action_effect_context import describe
from concession_risk import features,predict
from demonstration_context import measurements
from demonstration_scout import messages,scores,weights
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_store import save
from player_context import ACTION_KEYS
from sampling_protocol import policy_id

RUN=ROOT/"runs/tinker-imitation";EFFECT=RUN/"action-effects"
BASE=RUN/"scout-corrected-goal-search";PAIR=RUN/"goal-tuned-pair-distillation"
OUT=EFFECT/"scoreboard-branches"
H=180


def select(rows,goals,seed):
    rng=random.Random(seed+85952)
    selected={}
    for g in goals:
        for lo,hi in ((9,22),(23,45),(46,78)):
            options=[t for t in rows if lo<=g-t<=hi and t not in selected]
            if options:
                t=rng.choice(options);selected[t]="before_concession"
    controls=[t for t in rows if not any(0<g-t<=H for g in goals)]
    rng.shuffle(controls)
    control_count=max(2,len(selected))
    n_control=0
    for t in controls:
        if n_control>=control_count:
            break
        if all(abs(t-j)>90 for j in selected):
            selected[t]="other_threat";n_control+=1
    return selected


def sample_by_clock(rows,seed):
    rng=random.Random(seed+19311)
    result={}
    for start in range(0,3000-H,500):
        eligible=[t for t in rows if start<=t<start+500]
        if eligible:
            result[rng.choice(eligible)]="clock_sample"
    return result


def run(seed,prospective=False):
    folder=EFFECT/"clock-sampled-branches" if prospective else OUT
    target=folder/f"seed-{seed}.json"
    if target.exists():return
    cfg=json.loads((BASE/"features.json").read_text());info=cfg["demonstration_scout"]
    scout=weights(info["path"],info["sha256"])
    hazard=json.loads((RUN/"concession-risk/model.json").read_text());risk=weights(hazard["path"],hazard["sha256"])
    replies=json.loads((PAIR/"phase-context-search/ranked-responses.json").read_text())
    assert replies["policy"]==policy_id((PAIR/"sampler-checkpoint.txt").read_text().strip(),replies["system"])
    game=dict(features=cfg,system_prompt=replies["system"],view=12)
    def choose(s,h):
        game["decisions"]=h+[dict(state=s)]
        return replies["keys"][messages(game,len(h))[-1]["content"]]
    def step(s,h,k):
        nxt,_,done,_=env.step(ACTION_KEYS.index(k))
        return state(nxt[0],12,cfg),(h+[dict(state=dict(score=s["score"]),reply=k)])[-4:],done
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            s=state(env.reset()[0],12,cfg);h=[];candidates={};series=[];goals=[]
            for t in range(3001):
                series.append(s["score"]);usual=choose(s,h)
                if t%7==seed%7 and t<3000-H:
                    x=features(s)
                    if x is not None and predict(x,risk)>=hazard["thresholds"]["0.8"]:
                        f=measurements(s,h);v=scores(f,scout)
                        pair=[ACTION_KEYS[i] for i in sorted(v.argsort()[::-1][:2])]
                        if usual in pair:
                            candidates[t]=(env.get_state(),s,h,pair,usual,describe(f,pair))
                prev=s["score"];s,h,done=step(s,h,usual)
                if s["score"][1]>prev[1]:goals.append(t+1)
                assert done==(t==3000)
            series.append(s["score"]);final=s["score"]
            picked=sample_by_clock(candidates,seed) if prospective else select(candidates,goals,seed)
            cases=[]
            for t,group in sorted(picked.items()):
                snap,s,h,pair,usual,prompt=candidates[t]
                alt=next(k for k in pair if k!=usual)
                env.set_state(snap)
                assert state(env.unwrapped.observation()[0],12,cfg)==s
                if not cases and seed%8==0:
                    check,hc=s,h
                    for tick in range(t,3001):
                        check,hc,done=step(check,hc,choose(check,hc))
                        assert check["score"]==series[tick+1] and done==(tick==3000)
                    env.set_state(snap)
                cur,hist,done=step(s,h,alt)
                for tick in range(t+1,3001):
                    cur,hist,done=step(cur,hist,choose(cur,hist))
                    assert done==(tick==3000)
                    if tick+1==t+H:near=cur["score"]
                cases.append(dict(frame=t,group=group,prompt=prompt,pair=pair,usual=usual,score=s["score"],
                    outcomes={usual:dict(near=series[t+H],final=final),alt:dict(near=near,final=cur["score"])}))
        finally:env.close()
    save(target,dict(seed=seed,score=final,goals_conceded_at=goals,eligible=len(candidates),
                     policy=replies["policy"],cases=cases))


if __name__=="__main__":
    if sys.argv[1:]==["--sample-by-clock"]:
        from functools import partial
        folder=EFFECT/"clock-sampled-branches"
        folder.mkdir(exist_ok=True)
        seeds=list(range(7201,7261))
        save(folder/"design.json",dict(test=seeds,horizon=H,
            sample="One randomly selected eligible threat per 500-tick clock interval. The sampler only reads candidate times. Neither observed goals nor the alternative's outcome is available to it. Held out from all training and tuning."))
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(partial(run,prospective=True),seeds))
        sys.exit()
    if sys.argv[1:]:
        raise ValueError("Unknown sampling mode")
    train=list(range(7001,7121));test=list(range(7121,7181))
    OUT.mkdir(exist_ok=True)
    save(OUT/"design.json",dict(train=train,test=test,horizon=H,
        sample="Compare high-threat states from attacks that scored and attacks that did not. The outcome selects offline training examples only. "
        "Each prompt contains the present football situation and two fixed-order buttons. One changed key, then the identical frozen hosted policy on both branches through the final whistle."))
    order=[s for i,v in enumerate(test) for s in (train[2*i],train[2*i+1],v)]
    with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(run,order))
