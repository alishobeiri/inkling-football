"""Change the timing of one switch in a moving defense, with matched native states."""
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import dist, hypot
from statistics import mean

from test_closest_presser import OUT, ROOT, SCENARIO
from closest_presser import BACK, geometry, handoff
from demonstration_scout import messages
from evaluate_inkling import simulator_slot
from football_loop import football,state
from match_store import load_match, save
from phase_controls import native_controls, keys_for
from sampling_protocol import policy_id

RUN=ROOT/"runs/tinker-imitation"
PAIR=RUN/"goal-tuned-pair-distillation"
DEST=OUT/"timing-replays"
PLANS=("usual","switch_now","switch_after_half_second","cover_now")
HORIZON=100


def opportunities(g):
    rows=g["decisions"];candidates=[];last=-100
    previous=None
    for t,row in enumerate(rows[:-HORIZON]):
        s=row["state"];f=geometry(s)
        opportunity=(s["active"],f["other"],tuple(s["possession"])) if (f and
                     f["role"] in BACK and f["gap"][f["other"]]<=6 and handoff(f)) else None
        if opportunity and opportunity!=previous and t-last>50:
            candidates.append(t);last=t
        previous=opportunity
    return set(random.Random(61297+g["seed"]).sample(candidates,min(6,len(candidates))))


def run(seed,folder):
    path=DEST/f"seed-{seed}.json"
    if path.exists():return
    g=load_match(folder/f"match-{seed}.json");rows=g["decisions"];cfg=g["features"]
    chosen=opportunities(g)
    table=json.loads((PAIR/"phase-context-search/ranked-responses.json").read_text())
    assert table["policy"]==policy_id((PAIR/"sampler-checkpoint.txt").read_text().strip(),g["system_prompt"])
    def usual(s,h):
        game=dict(features=cfg,system_prompt=g["system_prompt"],decisions=h+[dict(state=s)])
        return table["keys"][messages(game,len(h))[-1]["content"]]
    name,indices,_=native_controls(False,True)
    keys={k:indices[a] for k,a in keys_for(False,True).items()}
    cases=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":name,
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            raw=env.reset()[0]
            for t,row in enumerate(rows):
                if t in chosen:
                    snap=env.get_state();start=row["state"];f=geometry(start)
                    assert state(raw,12,cfg)==start and handoff(f)
                    target=f["other"];origin=f["active"];outcomes={}
                    for plan in PLANS:
                        env.set_state(snap);s=start;h=rows[max(0,t-4):t]
                        reached=None;drift=0.;pressed=False;live=True;near=False;regain=None
                        original_y=float(raw["left_team"][origin][1])*83.6
                        for j in range(HORIZON):
                            k=usual(s,h)
                            if j==0 and plan=="cover_now":k=f["cover"]
                            if (j==0 and plan=="switch_now" or j==5 and plan=="switch_after_half_second") and live:
                                if s["active"]!=target and s["possession"]==start["possession"]:
                                    k="w";pressed=True
                            h=(h+[dict(frame=t+j,state=s,reply=k)])[-4:]
                            nxt,_,done,_=env.step(keys[k]);assert not done
                            cur=nxt[0];s=state(cur,12,cfg)
                            if plan=="usual":
                                assert k==rows[t+j]["reply"] and s==rows[t+j+1]["state"]
                            if s["possession"][0]==0 and regain is None:regain=j+1
                            live=live and s["mode"]=="normal" and s["possession"][0]!=0 and s["score"]==start["score"]
                            if live and s["active"]==target and reached is None:reached=j+1
                            if j<15 and f["flank"]:
                                y=float(cur["left_team"][origin][1])*83.6
                                drift=max(drift,(original_y-y)*f["flank"])
                            if live and s["possession"][0]==1:
                                ox,oy=cur["right_team"][s["possession"][1]]
                                near |= hypot((1+float(ox))*54.4,float(oy)*83.6)<20
                        outcomes[plan]=dict(pressed=pressed,reached=reached,regain=regain,early_drift=drift if f["flank"] else None,
                                            deep=near,goals_for=s["score"][0]-start["score"][0],goals_against=s["score"][1]-start["score"][1])
                    cases.append(dict(frame=t,controlled=origin,target=target,timing=handoff(f),outcomes=outcomes))
                    env.set_state(snap)
                raw=env.step(indices[row["action"]])[0][0]
            assert state(raw,12,cfg)==g["final_state"]
        finally:env.close()
    save(path,dict(seed=seed,cases=cases))


def summarize(seeds):
    cases=[case for seed in seeds for case in json.loads((DEST/f"seed-{seed}.json").read_text())["cases"]]
    report={}
    for p in PLANS:
        r=[c["outcomes"][p] for c in cases]
        drift=[x["early_drift"] for x in r if x["early_drift"] is not None]
        report[p]=dict(positions=len(r),fullback_positions=len(drift),mean_inward_drift_m=mean(drift),
            switches=sum(x["pressed"] for x in r),target_in_1s=sum(x["reached"] is not None and x["reached"]<=10 for x in r),
            regained=sum(x["regain"] is not None for x in r),deep=sum(x["deep"] for x in r),
            goals_for=sum(x["goals_for"] for x in r),goals_against=sum(x["goals_against"] for x in r))
    return report


if __name__=="__main__":
    DEST.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for stage,folder,seeds in (("development",RUN/"opponent-pass-forecast/baseline",range(5541,5561)),
                                   ("confirmation",RUN/"kick-memory/baseline",range(6001,6021))):
            list(pool.map(partial(run,folder=folder),seeds))
            result=summarize(seeds);save(DEST/f"{stage}.json",result)
            print(stage,result,flush=True)
