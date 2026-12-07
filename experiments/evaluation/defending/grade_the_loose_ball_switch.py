"""Follow the first additional loose-ball switch in every paired full Hard match."""
from collections import Counter
from pathlib import Path
from statistics import median
from time import sleep

from evaluate_the_upfield_switch import outcome
from hard_eval_metrics import comparison
from hard_evals import check, read
from match_store import save
from play_defensive_context_through_full_time import study
from trace_the_sprint_players_matches import OUT as TRACES, load, trace_path


def grade(group, paths):
    policy = "switch-for-loose-ball" + ("-archive" if group=="archived" else "")
    dest = study(policy)
    while not (dest/"against-sprint-player.json").exists():
        sleep(5)
    pairs = read(dest/"against-sprint-player.json")["pairs"]
    by_seed = {int(Path(p).stem[6:]):Path(p) for p in paths}
    check(set(by_seed)=={e["seed"] for e in pairs},"Different switch fixtures")
    rows = []
    clean = Counter()
    for pair in pairs:
        a,b = (s[0]>s[1]==0 for s in (pair["current"],pair["challenger"]))
        clean["gained"] += b and not a
        clean["lost"] += a and not b
        t = pair["first_changed_frame"]
        if t is None:
            continue
        seed = pair["seed"]
        trace = load(trace_path(group,by_seed[seed]))
        r = read(dest/policy/f"seed-{seed}.json")["records"][0]
        change = next(e for e in r["bypassed_choices"] if e["tick"]==t)
        s = trace["states"][t]
        check(s["possession"][0]==-1 and trace["tape"][t]==change["original"] and change["key"]=="w"
              and change["active"]==s["active"],"First difference was not the extra loose-ball switch")
        usual = outcome(s,trace["states"][t+1:t+81])
        switched = change["after"]
        check(usual["ticks"]==switched["ticks"],"Different time after the switch")
        rows.append(dict(seed=seed,tick=t,expected=change["nearest"],usual=usual,switched=switched))
    totals={}
    for arm in ("usual","switched"):
        v=[r[arm] for r in rows]
        times=[e["regain"] for e in v if e["regain"] is not None]
        totals[arm]=dict(regained=len(times),median_regain_ticks=median(times) if times else None,
                         conceded=sum(e["conceded"] for e in v),changed_shirt=sum(e["changed_outfielder"] for e in v),
                         median_distance_next_tick=median(e["first_gap"] for e in v) if v else None)
    coach=read(study("switch-upfield-player")/"observed-transition.json")["seed"]
    others=[p for p in pairs if p["seed"]!=coach]
    summary=dict(matches=len(pairs),first_switches=len(rows),clean_wins=clean,arms=totals,
                 received_expected_shirt=sum(r["switched"]["first_shirt"]==r["expected"] for r in rows),
                 excluding_coaching_seed=comparison(others)["totals"],records=rows)
    save(dest/"first-switch-outcomes.json",summary)
    print(group,{k:v for k,v in summary.items() if k!="records"},flush=True)


if __name__=="__main__":
    for group, paths in read(TRACES/"design.json")["fixtures"].items():
        grade(group,paths)
