"""Test preparing an outlet before a possible regain, including the approach detector's false alerts."""
from collections import Counter
from pathlib import Path
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from first_time_regain_outlet import outlet
from hard_evals import check, read, signature
from learn_regain_approach_warning import OUT as WARNING, inputs
from match_store import save
from player_context import KEY_TO_ACTION
from receiver_interception_risk import estimate
from replay_hard_game_choices import measures
from replay_outlet_options_on_fresh_games import replay_menus
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import UNIT
from test_counterattack_outlet_context import cached_player


OUT = WARNING/"pre-contact-outlet"
SYSTEM = ("You control @. Our goal is to the left. You may win a challenge in the next few tenths of a "
          "second. Decide whether to prepare an outlet before contact or continue the approach and reassess "
          "when the ball is yours. Keep the team safe if the opponent retains the ball." + BALANCED_SUFFIX)


def cases(game):
    model = read(WARNING/"model.json")
    last = -5
    for t,row in enumerate(game["decisions"][:-83]):
        s = row["state"]
        if s["score"] != [0,0]:
            break
        if t-last<5:
            continue
        x = inputs(s)
        if x is None or (prob:=estimate(x,model))<model["cut"]:
            continue
        last = t
        key = row["reply"]
        if key not in UNIT:
            continue
        opt = outlet(s)
        if not opt:
            continue
        head,r = opt
        phase = "Ball loose" if s["possession"][0]<0 else f"Their #{s['possession'][1]} has the ball"
        text = (f"0-0, our half. {phase}. @ #{s['active']} has about a {prob:.0%} chance of winning the ball "
                f"in the next 0.4 s. Present aim {KEY_TO_ACTION[head].replace('_',' ')}. "
                f"{key}=continue moving {KEY_TO_ACTION[key].replace('_',' ')} into the challenge | "
                f"p=request a short pass now for the first touch. Likely onside target #{r['shirt']} ({r['role']}), "
                f"{r['gain']:+.0f} m upfield. Estimated clearance {r['lane']:.1f} m along the route and "
                f"{r['room']:.1f} m at the receiver")
        yield t,"pre-contact outlet",text,text,dict(options=[key,"p"],comparison_prompts={"hosted":(SYSTEM,text)})
        return


def outcomes(future, start):
    n = start["active"]
    regain = None
    outlet_at = None
    lost = None
    streak = 0
    previous = None
    for j,z in enumerate(future[:30],1):
        if z["score"]!=start["score"] or z["mode"]!="normal":
            break
        team,shirt = z["possession"]
        if regain is None:
            if team==0:
                if shirt!=n:
                    break
                regain = j
            continue
        if team==1:
            lost = j
            break
        if team==0 and shirt!=n:
            streak = streak+1 if shirt==previous else 1
            if streak==3 and outlet_at is None:
                outlet_at = j
        else:
            streak = 0
        previous = shirt
    control = 0
    for s in future[:30]:
        if s["mode"]!="normal" or s["score"]!=start["score"]:
            break
        control += s["possession"][0]==0
    return dict(**measures(future,start),won_by_04s=regain is not None and regain<=4,
                controlled_ticks_3s=control,secure_outlet_3s=outlet_at is not None,regained_and_lost_3s=lost is not None)


def main():
    check(read(WARNING/"decision.json")["advance"],"Forecast did not meet both diagnostic gates")
    OUT.mkdir(exist_ok=True)
    source = read(WARNING/"design.json")["fixtures"]
    groups = {k:source[k] for k in ("public","archived")}
    frozen_json(OUT/"design.json",dict(fixtures=groups, evaluator=signature(Path(__file__)), model=signature(WARNING/"model.json"),
        system=SYSTEM,method="Use the first observable alert with a current carry and a reachable onside outlet per "
        "scoreless match. Count false alarms too. Compare a pass request before contact against continuing the "
        "original approach, with regular hosted decisions for the remaining eight seconds. On both sets require "
        "at least five real changes, more team-controlled ticks over three seconds, at least as many early regains "
        "and secure outlets, no more goals conceded and no fewer goals scored."))
    report = {}
    for group,files in groups.items():
        paths = list(map(Path,files))
        cache = cached_player(paths[0].parent)
        try:
            rows = collect(paths,group,cache,OUT,__file__)
        finally:
            cache.db.close()
            for c in cache.specialists.values():
                c.db.close()
        totals = {}
        for name in ("usual","early_pass","hosted"):
            c = Counter()
            for r in rows:
                key = r["choices"][name]
                o = r["arms"][key]["outcomes"]
                c.update({k:int(o[k]) for k in ("won_by_04s","controlled_ticks_3s","secure_outlet_3s",
                                                "regained_and_lost_3s","goals_for","goals_against")})
                c["changes"] += key!=r["choices"]["usual"]
            totals[name] = c
        a,b = totals["usual"],totals["hosted"]
        passed = (b["changes"]>=5 and b["controlled_ticks_3s"]>a["controlled_ticks_3s"] and
                  b["goals_against"]<=a["goals_against"] and all(b[k]>=a[k] for k in ("won_by_04s","secure_outlet_3s","goals_for")))
        report[group] = dict(situations=len(rows),groups=totals,passed=passed)
        save(OUT/"results.json",report)
        print(group,report[group],flush=True)
    save(OUT/"decision.json",dict(advance=all(r["passed"] for r in report.values())))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,cases,(),outcomes,diagnostic_buttons={"early_pass":"p"})
    else:
        main()
