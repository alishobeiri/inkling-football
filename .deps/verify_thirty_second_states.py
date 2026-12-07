"""Backfill and verify 30-second snapshots from completed terminal interventions."""
from concurrent.futures import ProcessPoolExecutor
import sys

from audit_pre_receipt_motion import groups
from evaluate_inkling import simulator_slot
from finish_forward_pass_returns import OUT as ROLLS,SPLITS
from finish_ground_outlet_matches import setup,state_hash
from forecast_remaining_hard_goals import snapshot
from learn_forward_loft import OUT as LOFT
from match_store import load_match,save
from play_crowded_warning import read

OUT=ROLLS/"short-state-snapshots"


def verify(job):
    from football_loop import state
    phase,path=job;name=path.name.replace("match-","seed-");dest=OUT/phase/name
    if dest.exists():return
    records=read(ROLLS/phase/name)["records"];result={};missing=[]
    for r in records:
        if r.get("after_30s"):result[str(r["tick"])]=r["after_30s"]
        else:missing.append(r)
    if missing:
        if phase=="random":source=LOFT/"unfiltered-return-samples"/phase/name
        else:
            mode=SPLITS[phase];source=LOFT/(mode+"-replay")/(mode+"-"+phase)/name
        forks={r["tick"]:r for r in read(source)["records"]}
        game=load_match(path);rows=game["decisions"];fs=game["features"]
        with simulator_slot():
            env,keys,ids=setup(game,path)
            try:
                obs=env.reset()[0];cursor=0
                for r in missing:
                    t=r["tick"]
                    for row in rows[cursor:t]:obs=env.step(ids[row["action"]])[0][0]
                    assert state(obs,12,fs)==rows[t]["state"]
                    snap=env.get_state();cursor=t
                    for k in r["buttons"][:300]:obs=env.step(ids[keys[k]])[0][0]
                    end=state(obs,12,fs);normal=rows[t+300]["state"]
                    assert state_hash(end)==forks[t]["arms"]["read"]["end_hash"] and state_hash(normal)==forks[t]["arms"]["current"]["end_hash"]
                    result[str(t)]={"current":snapshot(normal),"loft":snapshot(end)}
                    env.set_state(snap);obs=env.unwrapped.observation()[0]
            finally:env.close()
    save(dest,result)


def main(complete=False):
    jobs=[]
    for g,ps in groups().items():
        (OUT/g).mkdir(exist_ok=True,parents=True)
        for p in ps:
            if (ROLLS/g/p.name.replace("match-","seed-")).is_file():jobs.append((g,p))
            elif complete:raise ValueError(f"Terminal file missing for {g}/{p.name}")
    with ProcessPoolExecutor(2) as pool:list(pool.map(verify,jobs))
    print("Verified snapshot records for",len(jobs),"fixtures",flush=True)


if __name__=="__main__":main("--complete" in sys.argv)
