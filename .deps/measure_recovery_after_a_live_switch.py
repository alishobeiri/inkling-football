"""Measure recovery on the identical handover using both players' actual subsequent match inputs."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

from compare_challenge_followthrough import controls
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_danger_receipt_evals import metrics
from hard_evals import check,read,signature,verified_game
from match_store import save
from play_defensive_context_through_full_time import study
from replay_box_entry_choices import fixtures


BASE="handoff-trailing-marker"
PRESS="pressure-after-handover"
OUT=study(PRESS)/"regain-after-live-handover"
WINDOW=50


def recovery_summary(events):
    result={}
    for arm in ("usual","pressure"):
        windows=[e[arm] for e in events if e["ticks"]==WINDOW]
        got=[w["regain"]/10 for w in windows if w["regain"] is not None]
        result[arm]=dict(full_windows=len(windows),secure_regains=len(got),
                         within_1s=sum(v<=1 for v in got),within_3s=sum(v<=3 for v in got),
                         within_5s=len(got),goals_against=sum(w["conceded"] for w in windows),
                         median_seconds_among_regains=median(got) if got else None,
                         average_wait_capped_at_5s=(sum(got)+5*(len(windows)-len(got)))/len(windows) if windows else None)
    return result


def inspect(job):
    from football_loop import state
    pair,path=job
    n=pair["seed"]
    t=pair["first_changed_frame"]
    packets=[study(pol)/pol/f"seed-{n}.json" for pol in (BASE,PRESS)]
    stamp=[signature(path),*(signature(p) for p in packets)]
    dest=OUT/path.name
    if dest.is_file():
        r=read(dest)
        check(r["hashes"]==stamp,"Recorded handover changed")
        return r
    g=verified_game(path.parent,n)
    orig="".join(s["reply"] for s in g["decisions"])
    a,b=[read(p)["records"][0] for p in packets]
    orig,press=controls(a,orig),controls(b,orig)
    e=next(v for v in b["post_switch_actions"] if v["tick"]==t and v["stage"]=="first")
    check(orig[:t]==press[:t] and orig[t-1]=="w" and press[t]=="c" and orig[t]!="c" and e["pressure_after"],
          "First different native button did not start pressure after the same switch")
    fs=dict(g["features"],pressure=True)
    with simulator_slot():
        env,keys,ids=setup(dict(g,features=fs),path)
        try:
            raw=env.reset()[0]
            for z in orig[:t]:
                raw=env.step(ids[keys[z]])[0][0]
            s=state(raw,g["view"],fs)
            check(s["active"]==e["active"]!=e["previous"] and "pressure" not in s["sticky"],"Handover did not reproduce")
            snap=env.get_state()
            arms={}
            for key,tape in (("usual",orig),("pressure",press)):
                for repeat in range(2):
                    env.set_state(snap)
                    future=[state(env.step(ids[keys[k]])[0][0],g["view"],fs) for k in tape[t:t+WINDOW]]
                    if repeat:
                        check(previous==future,"Actual continuation did not reproduce")
                    previous=future
                arms[key]=metrics(s,future)
                arms[key]["pressure_first"]="pressure" in future[0]["sticky"]
            check(arms["pressure"]["pressure_first"] and not arms["usual"]["pressure_first"],"Different pressure state")
        finally:
            env.close()
    r=dict(hashes=stamp,seed=n,tick=t,ticks=len(future),previous=e["previous"],active=e["active"],**arms)
    save(dest,r)
    return r


def main():
    OUT.mkdir(exist_ok=True)
    paired=study(PRESS)/"against-switch-only.json"
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),pairs=signature(paired),
        method="Start at the first different native button in each affected full match. The same switch just "
        "transferred control to the same outfielder. Replay each player's own actual next five seconds twice. "
        "Count secure recoveries by one, three and five seconds. When no secure regain occurs, use five seconds "
        "for the capped wait, including attacks ending in a goal or stoppage. The median uses only regains."))
    pairs=read(paired)
    paths={int(p.stem[6:]):p for p in fixtures()["public"]}
    jobs=[(r,paths[r["seed"]]) for r in pairs["pairs"] if r["first_changed_frame"] is not None]
    with ProcessPoolExecutor(2) as pool:
        records=list(pool.map(inspect,jobs))
    r=dict(matches=pairs["matches"],affected=len(records),native_first_presses=sum(e["pressure"]["pressure_first"] for e in records),
           arms=recovery_summary(records),match_totals=pairs["totals"])
    save(OUT/"results.json",r)
    print(r,flush=True)


if __name__=="__main__":
    main()
