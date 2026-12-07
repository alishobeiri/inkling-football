"""Build a library of first recovery movements and outcomes from the frozen hard reference."""
from concurrent.futures import ProcessPoolExecutor
import json

from benchmark_reference_hard import OUT as BENCH
from compare_clean_defenses import frozen_json
from evaluate_inkling import DIFFICULTIES,simulator_slot
from fit_crowded_regain_warning import LEDGER
from match_store import save
from passing_targets import held_key
from play_crowded_warning import read
from player_context import ACTION_KEYS
from recovery_examples import MIRROR, geometry, transition
from short_pass_projection import UNIT

OUT=LEDGER/"examples-of-defensive-recovery"


def extract(seed):
    from football_loop import football,state
    game=read(BENCH/f"seed-{seed}.json")
    assert game["difficulty"]=="hard" and len(game["actions"])==3001
    rows=[]
    with simulator_slot():
        env=football.create_environment(env_name=DIFFICULTIES["hard"],representation="raw",
            other_config_options=dict(game_engine_random_seed=seed,episode_number=seed%2,action_set="default",
                                      render_resolution_x=960,render_resolution_y=540))
        try:
            obs=env.reset()[0]
            for tick,button in enumerate(game["actions"]):
                rows.append(dict(state=state(obs,12,{"demonstration_context":True}),reply=ACTION_KEYS[button]))
                batch,_,done,_=env.step(button)
                assert done==(tick==3000)
                obs=batch[0]
            assert list(obs["score"])==game["score"]
        finally:
            env.close()
    records=[]
    for i in range(1,len(rows)-31):
        start=transition(rows,i)
        if start is None or (i-start)%3:
            continue
        s=rows[i]["state"]
        n=s["active"]
        x,flip,detail=geometry(s,i-start)
        if sum((a-b)**2 for a,b in zip(detail[0],detail[1]))>16**2:
            continue
        key=held_key(s)
        for q in rows[i:i+3]:
            z=q["state"]
            if z["mode"]!="normal" or z["active"]!=n or z["possession"][0]!=1:
                break
            if q["reply"] in UNIT:
                key=q["reply"]
                break
            if q["reply"] not in ("5","r","R"):
                key=None
                break
        if not key:
            continue
        recovered=False
        for q in rows[i+1:i+31]:
            z=q["state"]
            if z["mode"]!="normal" or z["score"]!=s["score"]:
                break
            if z["possession"][0]==0:
                recovered=True
                break
        records.append(dict(seed=seed,spell=f"{seed}/{start}",tick=i,x=[round(float(v),4) for v in x],
                            key=MIRROR[key] if flip else key,recovery=recovered))
    return records


def main():
    OUT.mkdir(exist_ok=True)
    seeds=read(BENCH/"design.json")["seeds"]
    frozen_json(OUT/"design.json",dict(seeds=seeds,
        method="Independently replay the frozen reference's twenty hard fixtures. At the start and sampled follow-up ticks of each own-half turnover, map its first movement in the next three ticks to the carrier's side of the pitch. Include successful and unsuccessful possessions. Use normalized relative position and momentum of the carrier and defender, nearby help, and pitch coordinates. Votes draw from nine distinct possessions. The context reports how often the matching team regained possession within three seconds."))
    with ProcessPoolExecutor(3) as pool:
        records=[r for batch in pool.map(extract,seeds) for r in batch]
    save(OUT/"model.json",dict(examples=json.dumps(records,separators=(",",":"))))
    print(len(records),"movements",len({r["spell"] for r in records}),"turnovers",flush=True)


if __name__=="__main__":
    main()
