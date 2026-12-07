"""Compare a short marking run with the normal Inkling policy from identical native states."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from concession_risk import messages as normal
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_store import save
from player_context import ACTION_KEYS,system_prompt
from tactical_context import xy
from test_concession_briefings import briefing
from wing_marking import describe,opportunity

WING=ROOT/"runs/tinker-imitation/concession-risk/inside-runner"
OUT=WING/"outcome-training"
HORIZON=140


def collect(seed,split):
    path=OUT/split/f"seed-{seed}.json"
    if path.exists():return
    game,answers=briefing("players-top20")
    model=json.loads((WING/"forecast/model.json").read_text())
    fs=game["features"];fs["wing_marking"]=dict(**model,system=system_prompt(12,SCENARIO,1,(WING/"coaching/fable.txt").read_text().strip()))
    def ordinary(s,h):
        game["decisions"]=h+[dict(state=s)]
        a,b=normal(game,len(h))
        return answers[a["content"]][b["content"]]
    def candidate(s,h):
        game["decisions"]=h+[dict(state=s)]
        return opportunity(game,len(h))
    def advance(s,h,k):
        raw,_,done,_=env.step(ACTION_KEYS.index(k))
        return state(raw[0],12,fs),(h+[dict(state=s,reply=k)])[-12:],done
    groups=defaultdict(list);rng=random.Random(96413+seed)
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set="default",render_resolution_x=960,render_resolution_y=540))
        try:
            s=state(env.reset()[0],12,fs);h=[];start=0;states=[]
            for t in range(3001):
                states.append(s)
                if s["mode"]!="normal" or s["possession"][0]==0:start=t
                f=candidate(s,h) if t<3001-HORIZON else None
                k=ordinary(s,h)
                if f:
                    assert k==f["usual"]
                    groups[start,f["phase"]].append((t,env.get_state(),h,s,f))
                s,h,done=advance(s,h,k);assert done==(t==3000)
            states.append(s)
            selected=[rng.choice(v) for v in groups.values()]
            if len(selected)>8:selected=rng.sample(selected,8)
            cases=[]
            for t,snap,h0,s0,f0 in sorted(selected,key=lambda e:e[0]):
                outcomes={}
                for variant in ("usual","mark"):
                    env.set_state(snap);s=s0;h=h0;inputs=[];first_regain=None;danger_ticks=0;hold=0
                    tracking=variant=="mark"
                    for step in range(HORIZON):
                        k=ordinary(s,h)
                        # Execute the explicit alternative for no more than one moving defensive assignment.
                        tracking=(tracking and step<8 and s["active"]==s0["active"] and s["score"]==s0["score"]
                                  and s["mode"]=="normal" and s["possession"]==s0["possession"])
                        if tracking:
                            f=candidate(s,h)
                            if f is not None and f["phase"]==f0["phase"]:
                                k=f["route"];inputs.append([step,k])
                        s,h,done=advance(s,h,k);assert not done
                        if variant=="usual":assert s==states[t+step+1]
                        if s["score"]==s0["score"]:
                            hold=hold+1 if s["possession"][0]==0 else 0
                            if hold>=3 and first_regain is None:first_regain=step-1
                            x,y=xy(s["ball"]);danger_ticks+=s["possession"][0]==1 and (1+x)*54.4<20 and abs(y)*54.4<14
                    assert variant=="usual" or inputs and inputs[0]==[0,f0["route"]]
                    outcomes[variant]=dict(gf=s["score"][0]-s0["score"][0],ga=s["score"][1]-s0["score"][1],
                                          regain=first_regain,danger_ticks=danger_ticks,inputs=inputs)
                cases.append(dict(tick=t,facts=f0,normal_order=describe(f0),reverse_order=describe(f0,"reverse"),outcomes=outcomes))
        finally:env.close()
    save(path,dict(seed=seed,score=states[-1]["score"],cases=cases))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    splits=dict(train=list(range(8521,8665)),tune=list(range(8665,8697)),test=list(range(8697,8737)))
    save(OUT/"design.json",dict(seeds=splits,horizon_ticks=HORIZON,marking_ticks=8,
         method="Sample up to one actionable mark per phase per opposing attack, using only past and present observations for eligibility. Start two branches at identical native player and ball states. One keeps the frozen hosted replies throughout. The other tries covering for up to eight decisions with the same controlled player, then resumes the frozen actor. Labels use actual goals for and against over the next fourteen seconds. Publish regain and box access separately for diagnosis. Reserve matches by seed."))
    with ProcessPoolExecutor(max_workers=5) as pool:
        for split,seeds in splits.items():
            (OUT/split).mkdir(exist_ok=True)
            list(pool.map(partial(collect,split=split),seeds));counts=Counter()
            for seed in seeds:
                for c in json.loads((OUT/split/f"seed-{seed}.json").read_text())["cases"]:
                    a,b=c["outcomes"]["usual"],c["outcomes"]["mark"]
                    counts.update(positions=1,prevented=max(0,a["ga"]-b["ga"]),introduced=max(0,b["ga"]-a["ga"]),
                                  extra_scored=max(0,b["gf"]-a["gf"]),lost_scored=max(0,a["gf"]-b["gf"]))
            save(OUT/f"{split}.json",counts);print(split,dict(counts),flush=True)
