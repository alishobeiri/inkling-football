"""Check the shirt actually controlled on the first tick after each early switch."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from fit_incoming_receiver import sources
from match_store import load_match,save
from probe_incoming_receiver_policy import OUT


def inspect(path):
    from football_loop import state
    f=OUT/"development"/path.name.replace("match-","seed-")
    records={r["tick"]:r for r in json.loads(f.read_text())["records"] if r["chosen"]=="w" and r["chosen"]!=r["tag"]["original"]}
    if not records:return []
    game=load_match(path);rows=game["decisions"];result=[]
    with simulator_slot():
        env,keys,ids=setup(game,path)
        try:
            obs=env.reset()[0]
            for i,r in enumerate(rows[:max(records)+1]):
                if i in records:
                    item=records[i];assert state(obs,12,game["features"])==r["state"]
                    snap=env.get_state();out={}
                    for arm,data in item["arms"].items():
                        env.set_state(snap);active=[]
                        for button in data["buttons"][:12]:
                            z=env.step(ids[keys[button]])[0][0];active.append(int(z["active"]))
                        out[arm]=active
                    env.set_state(snap)
                    result.append(dict(seed=game["seed"],tick=i,prior=r["state"]["active"],
                        nearest=item["tag"]["nearest"],first_twelve_shirts=out))
                obs=env.step(ids[r["action"]])[0][0]
        finally:env.close()
    return result


if __name__=="__main__":
    with ProcessPoolExecutor(3) as pool:records=[row for group in pool.map(inspect,sources()["tune"][:30]) for row in group]
    counts=Counter()
    for r in records:
        old,new=r["first_twelve_shirts"]["current"],r["first_twelve_shirts"]["read"]
        counts.update(switches=1,immediate_different_from_before=new[0]!=r["prior"],
            immediate_nearest=new[0]==r["nearest"],usual_immediate_nearest=old[0]==r["nearest"],
            nearest_within_three=r["nearest"] in new[:3],nearest_within_twelve=r["nearest"] in new)
    save(OUT/"switch-replays.json",dict(counts=counts,records=records));print(counts,flush=True)
