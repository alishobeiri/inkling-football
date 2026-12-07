"""Measure the extra reach and opportunity cost of continuing to switch throughout a defensive attack."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import hypot
import json

from replay_switch_sequences import OUT as PROBE, PAIR, RUN, SCENARIO, snapshots
from demonstration_scout import messages
from evaluate_inkling import simulator_slot
from football_loop import football,state
from match_store import load_match,save
from phase_controls import keys_for,native_controls
from sampling_protocol import policy_id

OUT=PROBE/"longer-attempts"
HORIZON=120


def play(seed,source):
    path=OUT/f"seed-{seed}.json"
    if path.exists():return
    g=load_match(source/f"match-{seed}.json");rr=g["decisions"];cfg=g["features"]
    starts=snapshots(g)
    scores=json.loads((PAIR/"phase-context-search/ranked-responses.json").read_text())
    cp=(PAIR/"sampler-checkpoint.txt").read_text().strip()
    assert policy_id(cp,g["system_prompt"])==scores["policy"]
    name,indices,_=native_controls(False,True);buttons={k:indices[a] for k,a in keys_for(False,True).items()}
    game=dict(view=12,features=cfg,system_prompt=g["system_prompt"])
    def ordinary(s,h):
        game["decisions"]=h+[dict(state=s)]
        return scores["keys"][messages(game,len(h))[-1]["content"]]
    cases=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":name,
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            raw=env.reset()[0]
            for tick,row in enumerate(rr):
                if tick in starts:
                    s=row["state"];assert state(raw,12,cfg)==s
                    snap=env.get_state();dest=starts[tick];outs={}
                    for mode,cap in (("four",4),("until_attack_changes",None)):
                        env.set_state(snap);cur=s;h=rr[max(0,tick-4):tick];sent=0;elapsed=None
                        reason=None;last_shirt=cur["active"];visited=[last_shirt];recovered=False;deep=False
                        for j in range(HORIZON):
                            bx,by=cur["ball"][:2];x,y=cur["ours"][dest]
                            if reason is None:
                                if cur["mode"]!="normal" or cur["possession"][0]!=1 or cur["score"]!=s["score"]:
                                    reason="attack changed"
                                elif cur["active"]==dest:
                                    reason="reached";elapsed=j
                                elif hypot((1+bx)*54.4,by*83.6)<14:
                                    reason="immediate shot threat"
                                elif hypot((x-bx)*54.4,(y-by)*83.6)>20:
                                    reason="midfielder too far"
                            do_switch=reason is None and (cap is None or sent<cap)
                            key="w" if do_switch else ordinary(cur,h)
                            sent+=do_switch
                            h=(h+[dict(state=cur,reply=key)])[-4:]
                            nxt,_,done,_=env.step(buttons[key]);assert not done
                            cur=state(nxt[0],12,cfg)
                            if reason is None and cur["active"]!=last_shirt:
                                last_shirt=cur["active"];visited.append(last_shirt)
                            recovered|=cur["possession"][0]==0
                            bx,by=cur["ball"][:2]
                            deep|=cur["possession"][0]==1 and hypot((1+bx)*54.4,by*83.6)<20
                        outs[mode]=dict(presses=sent,reached=reason=="reached",ticks_to_target=elapsed,
                            reason=reason or "still defending",shirts=visited,regained=recovered,opponent_in_20m=deep,
                            scored=cur["score"][0]-s["score"][0],conceded=cur["score"][1]-s["score"][1])
                    cases.append(dict(frame=tick,target=dest,outcomes=outs))
                    env.set_state(snap)
                nxt,_,done,_=env.step(indices[row["action"]]);raw=nxt[0]
                assert done==(tick==3000)
            assert state(raw,12,cfg)==g["final_state"]
        finally:env.close()
    save(path,dict(seed=seed,cases=cases))


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    cohorts=(("development",RUN/"opponent-pass-forecast/baseline",list(range(5541,5561))),
             ("confirmation",RUN/"kick-memory/baseline",list(range(6001,6021))))
    save(OUT/"design.json",dict(method="From identical positions keep the original midfield target. Compare four successive native presses with pressing each tick until the shirt is selected, the attack changes, a shot inside 14 m becomes possible, or the target moves more than 20 m away. Observe both branches for 12 seconds. Check exact shirt, cycling, time, recoveries and goals.",seeds={k:s for k,f,s in cohorts}))
    with ProcessPoolExecutor(max_workers=2) as pool:
        for label,folder,seeds in cohorts:
            list(pool.map(partial(play,source=folder),seeds))
            cases=[c for s in seeds for c in json.loads((OUT/f"seed-{s}.json").read_text())["cases"]]
            summary={}
            for mode in ("four","until_attack_changes"):
                rows=[c["outcomes"][mode] for c in cases]
                summary[mode]=dict(positions=len(rows),**{k:sum(r[k] for r in rows) for k in
                    ("presses","reached","regained","opponent_in_20m","scored","conceded")},
                    revisits=sum(len(r["shirts"])!=len(set(r["shirts"])) for r in rows))
            save(OUT/f"{label}.json",summary);print(label,summary,flush=True)
