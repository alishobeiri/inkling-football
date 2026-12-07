"""Check how much space a carrier actually gains six native ticks after choosing a turn."""
from concurrent.futures import ProcessPoolExecutor
from math import dist
from statistics import median
import sys

from audit_pre_receipt_motion import groups
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match,save
from play_crowded_warning import read
from shot_preparation import metres
from test_carrier_escape_lane import OUT


def one(job):
    from football_loop import state
    group,path=job
    records=read(OUT/group/path.name.replace("match-","seed-"))["records"]
    changed=[r for r in records if r["chosen"]!=r["tag"]["original"]]
    if not changed:return []
    game=load_match(path);rows=game["decisions"];measured=[]
    with simulator_slot():
        env,keys,ids=setup(game,path)
        try:
            raw=env.reset()[0];cursor=0
            for r in changed:
                tick=r["tick"]
                for row in rows[cursor:tick]:raw=env.step(ids[row["action"]])[0][0]
                assert state(raw,12,game["features"])==rows[tick]["state"]
                n=int(raw["active"]);start=metres(raw["left_team"][n]);snapshot=env.get_state()
                metrics={}
                for arm in ("current","read"):
                    env.set_state(snapshot)
                    for k in r["arms"][arm]["buttons"][:6]:raw=env.step(ids[keys[k]])[0][0]
                    pos=metres(raw["left_team"][n])
                    if arm=="current":assert state(raw,12,game["features"])==rows[tick+6]["state"]
                    metrics[arm]=dict(gap=min(dist(pos,metres(p)) for j,p in enumerate(raw["right_team"]) if raw["right_team_active"][j]),
                        retains=bool(raw["ball_owned_team"]==0 and raw["ball_owned_player"]==n and raw["game_mode"]==0),
                        forward=float(pos[0]-start[0]),lateral=float(pos[1]-start[1]))
                measured.append(dict(seed=game["seed"],tick=tick,**metrics))
                env.set_state(snapshot);raw=env.unwrapped.observation()[0];cursor=tick
        finally:env.close()
    return measured


def main(group):
    with ProcessPoolExecutor(3) as pool:
        rows=[r for items in pool.map(one,[(group,p) for p in groups()[group]]) for r in items]
    assert len(rows)==read(OUT/(group+".json"))["changed"]
    kept=[r for r in rows if r["current"]["retains"] and r["read"]["retains"]]
    report=dict(changed=len(rows),same_carrier_in_both=len(kept),retained={a:sum(r[a]["retains"] for r in rows) for a in ("current","read")},
                larger_actual_gap=sum(r["read"]["gap"]>r["current"]["gap"]+.1 for r in kept),
                median_gap_change_m=round(median(r["read"]["gap"]-r["current"]["gap"] for r in kept),2) if kept else None,
                decisions=rows)
    save(OUT/(group+"-physical.json"),report)
    print({k:v for k,v in report.items() if k!="decisions"},flush=True)


if __name__=="__main__":
    main(sys.argv[1])
