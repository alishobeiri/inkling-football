"""Compare one changed defensive button with the same frozen hosted actor thereafter."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import random
import sys
from collections import Counter

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from concession_risk import messages as frozen
from danger_intervention import situation
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_store import load_match,save
from phase_controls import keys_for,native_controls
from test_concession_briefings import briefing

RISK=ROOT/"runs/tinker-imitation/concession-risk"
OUT=RISK/"danger-interventions"
H=120
ARCHIVES=(RISK/"midfield-screen/development/usual",RISK/"midfield-screen/switch-series-matches/forecast-validation/usual")


def choose_cases(candidates,goals,seed,diagnostic):
    rng=random.Random(37697+seed);selected={}
    if diagnostic:
        for goal in goals:
            for lo,hi in ((6,15),(16,33),(34,55)):
                pool=[i for i in candidates if lo<=goal-i<=hi and i not in selected]
                if pool:selected[rng.choice(pool)]="preceded goal"
    # Sample one time per short opposing attack segment. Each bucket uses
    # only the clock and observed play, independently of eventual outcomes.
    by_phase={}
    for t,(_,_,_,phase,*_) in candidates.items():
        by_phase.setdefault((phase,(t-phase)//35),[]).append(t)
    times=[rng.choice(ticks) for ticks in by_phase.values()]
    for t in rng.sample(times,min(14,len(times))):
        selected.setdefault(t,"clock sample")
    return selected


def run(seed,group):
    target=OUT/group/f"seed-{seed}.json"
    if target.exists():return
    ref=None
    if group=="diagnostic":
        path=next(p/f"match-{seed}.json" for p in ARCHIVES if (p/f"match-{seed}.json").exists())
        ref=load_match(path)
    game,answers=briefing("players-top20")
    cfg=game["features"];action_set,idx,_=native_controls(False,True)
    codes={k:idx[v] for k,v in keys_for(False,True).items()}
    def choose(s,h):
        game["decisions"]=h+[dict(state=s)]
        m=frozen(game,len(h));return answers[m[0]["content"]][m[1]["content"]]
    def advance(s,h,k):
        obs,_,done,_=env.step(codes[k])
        return state(obs[0],12,cfg),(h+[dict(state=s,reply=k)])[-4:],done
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":action_set,
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            s=state(env.reset()[0],12,cfg);h=[];phase=0;last=-9
            cand={};goals=[];states=[];buttons=[]
            for t in range(3001):
                normal=choose(s,h);states.append(s);buttons.append(normal)
                if ref is not None:
                    row=ref["decisions"][t]
                    assert row["state"]==s and row["reply"]==normal
                if s["possession"][0]==0 or s["mode"]!="normal":phase=t
                elif t-last>=4 and t<3001-H:
                    result=situation(s)
                    if result and any(k!=normal for k in result[1].values()):
                        cand[t]=(env.get_state(),s,h,phase,result,normal);last=t
                old=s["score"];s,h,done=advance(s,h,normal)
                if s["score"][1]>old[1]:goals.append(t+1)
                assert done==(t==3000)
            states.append(s);final=s["score"]
            if ref is not None:assert ref["final_state"]==s
            picked=choose_cases(cand,goals,seed,ref is not None)
            cases=[]
            for t,kind in sorted(picked.items()):
                snap,start,h0,_,(features,menus),normal=cand[t];out={}
                for first in dict.fromkeys([normal,*menus.values()]):
                    env.set_state(snap);cur=start;hist=h0;k=first
                    regain=None;penalty=False
                    for off in range(H):
                        cur,hist,done=advance(cur,hist,k);assert not done
                        if first==normal:assert cur==states[t+off+1]
                        if regain is None and cur["possession"][0]==0:regain=off+1
                        penalty|=cur["mode"]=="penalty" and cur["ball"][0]<0
                        if off+1<H:k=choose(cur,hist)
                    out[first]=dict(gf=cur["score"][0]-start["score"][0],ga=cur["score"][1]-start["score"][1],
                                    regained=regain,penalty=penalty)
                cases.append(dict(tick=t,kind=kind,facts=features,buttons=menus,usual=normal,outcomes=out))
        finally:env.close()
    save(target,dict(seed=seed,group=group,score=final,goals=goals,cases=cases))


if __name__=="__main__":
    parts={"diagnostic":[*range(7351,7371),*range(7601,7621)],"training":list(range(8001,8113)),
           "tuning":list(range(8113,8141)),"test":list(range(8141,8181))}
    OUT.mkdir(exist_ok=True,parents=True)
    save(OUT/"design.json",dict(seeds=parts,horizon=H,policy="Frozen players-top20 Inkling. One changed one-token action, then the existing hosted replies to the exact same ranked context, recomputed from each moving branch. Use score differences. Future goals select some retrospective diagnostic examples only. Training, tuning and test are sampled by attack and clock; splits are disjoint by match."))
    for key in parts:(OUT/key).mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        for group,seeds in parts.items():
            list(pool.map(partial(run,group=group),seeds))
            summary=Counter()
            for seed in seeds:
                data=json.loads((OUT/group/f"seed-{seed}.json").read_text())
                summary["matches"]+=1;summary["conceded_in_full_games"]+=data["score"][1]
                for c in data["cases"]:
                    summary["positions"]+=1
                    normal=c["outcomes"][c["usual"]]["ga"]
                    summary["baseline_conceded_in_window"]+=normal>0
                    summary["some_alternative_prevented_goal"]+=min(r["ga"] for r in c["outcomes"].values())<normal
                    summary["some_alternative_allowed_extra_goal"]+=max(r["ga"] for r in c["outcomes"].values())>normal
            save(OUT/f"{group}.json",dict(summary));print(group,dict(summary),flush=True)
