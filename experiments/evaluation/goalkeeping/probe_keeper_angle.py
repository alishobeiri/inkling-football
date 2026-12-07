"""Isolate the keeper's movement in screened and unscreened one-on-ones on native hard fixtures."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from math import dist
import sys

from probe_pass_handoff import ROOT, SOURCES
from evaluate_inkling import simulator_slot
from keeper_angle import M, exposed
from match_store import load_match, save
from phase_controls import native_controls, options
from tactical_context import xy

OUT = ROOT/"runs/hard-development/keeper-angle"
TICKS = 60


def engine(job):
    from football_loop import football, state
    path, phase = job
    target = OUT/phase/path.name.replace("match-", "seed-")
    if target.exists():
        return json.loads(target.read_text())
    game = load_match(path)
    rows,seed = game["decisions"],game["seed"]
    start_ticks=[]
    for i in range(len(rows)-TICKS):
        if (not start_ticks or i-start_ticks[-1] >= TICKS) and exposed(rows,i):
            start_ticks.append(i)
    fs = dict(game["features"],keeper_rush={})
    name,ids,_ = native_controls(*options(fs))
    scenario=json.loads((path.parent/"settings.json").read_text())["scenario"]
    assert scenario=="11_vs_11_hard_stochastic"
    result=[]
    with simulator_slot():
        env=football.create_environment(env_name=scenario, representation="raw", other_config_options=dict(
            game_engine_random_seed=seed, episode_number=seed%2, action_set=name,
            render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            for i,row in enumerate(rows):
                if i in start_ticks:
                    start = row["state"]
                    assert state(raw,12,fs)==start
                    snap=env.get_state()
                    outcomes={}
                    for mode,length,live in (("usual",0,False),("sham6",6,False),("rush6",6,True),
                                             ("sham12",12,False),("rush12",12,True)):
                        env.set_state(snap)
                        positions=[]
                        recovered=None
                        for age in range(TICKS):
                            act=rows[i+age]["action"]
                            if length and age in (0,length):
                                act=("keeper_rush" if age==0 else "release_keeper_rush") if live else "idle"
                            batch,_,done,_=env.step(ids[act])
                            assert not done
                            obs=batch[0]
                            if age<15:
                                positions.append(xy(obs["left_team"][0]))
                            if recovered is None and obs["ball_owned_team"]==0:
                                recovered=age+1
                        outcome=dict(ga=int(obs["score"][1])-start["score"][1],gf=int(obs["score"][0])-start["score"][0],
                                     regained=recovered,positions=positions)
                        if mode=="usual":
                            assert state(obs,12,fs)==rows[i+TICKS]["state"]
                        outcomes[mode]=outcome
                    for length in (6,12):
                        real=outcomes[f"rush{length}"]
                        sham=outcomes[f"sham{length}"]
                        real["keeper_moved_m"]=round(max(dist(a,b)*M for a,b in zip(real["positions"],sham["positions"])),2)
                    for o in outcomes.values():
                        del o["positions"]
                    result.append(dict(seed=seed,tick=i,outcomes=outcomes))
                    env.set_state(snap)
                raw=env.step(ids[row["action"]])[0][0]
            assert state(raw,12,fs)==game["final_state"]
        finally:
            env.close()
    save(target,result)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    sources = [sorted((OUT.parent/source/"development/hard/usual").glob("match-*.json")) for source in SOURCES]
    splits = {"development":sources[0]+sources[1],"reserved":sources[2]+sources[3]}
    assert len({p.name for ps in splits.values() for p in ps})==80 and all(len(ps)==40 for ps in splits.values())
    design = dict(seeds={k:[int(p.stem.split("-")[1]) for p in ps] for k,ps in splits.items()},
                  gate="Require fewer goals conceded than ordinary play and the matched sham, at least as many goals scored as ordinary play, and a visible keeper movement over 0.5m in at least ten cases. Repeat on disjoint reserved fixtures before a hosted full-match test.",
                  method="Use all qualifying unscreened central attacks. Change only the initial button and its release after six or twelve ticks. For each length replay a sham with idle at both timestamps. Every other button follows the archived trace for six seconds. This isolates native mechanics; divergent open-loop branches are diagnostics.")
    frozen=OUT/"design.json"
    if frozen.exists(): assert json.loads(frozen.read_text())==design
    else: save(frozen,design)
    active={6,12}
    for stage,paths in splits.items():
        (OUT/stage).mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=3) as pool:
            records=[r for batch in pool.map(engine,[(p,stage) for p in paths]) for r in batch]
        stats={}
        for mode in ("usual","sham6","rush6","sham12","rush12"):
            c=Counter()
            for r in records:
                o=r["outcomes"][mode]
                c.update(windows=1,ga=o["ga"],gf=o["gf"],regained=o["regained"] is not None,
                         movement_over_half_metre=o.get("keeper_moved_m",0)>.5)
            stats[mode]=c
        active={n for n in active if stats[f"rush{n}"]["ga"]<min(stats["usual"]["ga"],stats[f"sham{n}"]["ga"])
                and stats[f"rush{n}"]["gf"]>=stats["usual"]["gf"] and stats[f"rush{n}"]["movement_over_half_metre"]>=10}
        save(OUT/(stage+".json"),dict(stats=stats,passed=sorted(active)))
        print(stage,stats,sorted(active),flush=True)
        if not active:break
    save(OUT/"decision.json",dict(stage=stage,passed=sorted(active)))


if __name__=="__main__":
    main()
