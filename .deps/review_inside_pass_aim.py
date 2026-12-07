"""Measure what happened between requesting an inside pass and the first change of possession."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

from audit_turnover_steps import ROOT
from match_store import load_match, save
from passing_targets import held_key, receivers, receiver_on_heading
from switch_play import briefing, initial
from test_switch_play import OUT


def attempts(path):
    game = load_match(path)
    rows = game["decisions"]
    blocked_through = -1
    results = []
    for i, row in enumerate(rows):
        if i <= blocked_through or row["reply"] != "p":
            continue
        cue = briefing(game,i)
        if not cue or "p" not in cue[1]:
            continue
        follow = cue[0].startswith("You have aimed")
        plan = initial(game, i-1 if follow else i)
        s = row["state"]
        heading = held_key(s)
        if not plan or plan[2][2] != "p" or (not follow and plan[1] != "p") or heading != plan[2][1]:
            continue
        earlier = False
        for previous in reversed(rows[max(0,i-8):i]):
            old = previous["state"]
            if old["mode"] != "normal" or old["score"] != s["score"] or old["possession"] != s["possession"]:
                break
            if previous["reply"] in ("p","h","l","s"):
                earlier = True
                break
        before, changed, extra_kick = True, False, False
        target = plan[2][3]
        launch_target = target
        outcome = "unresolved"
        for j in range(i+1,min(i+46,len(rows))):
            z = rows[j]["state"]
            blocked_through = j
            if z["score"] != s["score"] or z["mode"] != "normal":
                break
            side, shirt = z["possession"]
            if before and z["possession"] != s["possession"]:
                last = rows[j-1]["state"]
                aim = held_key(last)
                if aim and last["active"] == s["active"]:
                    mx,my,receivers_now = receivers(last,rows[j-2]["state"] if j>1 else None)
                    launch_target = receiver_on_heading(mx,my,receivers_now,aim,.16)[0]
                before = False
            if side == 1:
                outcome = "opponent"
                break
            if side == 0 and shirt != s["active"]:
                outcome = "teammate"
                break
            if before and z["active"] == s["active"]:
                changed |= held_key(z) != heading
                extra_kick |= rows[j]["reply"] in ("p","h","l","s")
        else:
            shirt = None
        results.append(dict(seed=game["seed"],tick=i,prior_kick=earlier,changed_heading=changed,
                            more_kicks=extra_kick,outcome=outcome,
                            intended=outcome=="teammate" and shirt==target,
                            last_aim_receiver=outcome=="teammate" and shirt==launch_target))
    return results


def main():
    groups = dict(development=OUT/"development/inside", confirmation=OUT/"confirmation/inside",
                  fresh=ROOT/"runs/staged-reliability/medium/20261202T123734152293Z")
    totals = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for group, folder in groups.items():
            counts = defaultdict(Counter)
            for cases in pool.map(attempts,sorted(folder.glob("match-*.json"))):
                for c in cases:
                    for name in ["all", "recent kick" if c["prior_kick"] else "no recent kick",
                                 "changed heading" if c["changed_heading"] else "held heading",
                                 "additional button" if c["more_kicks"] else "no additional button"]:
                        counts[name].update([c["outcome"]])
                        counts[name].update(attempts=1,intended=c["intended"],last_aim_receiver=c["last_aim_receiver"])
            totals[group] = counts
            print(group,dict(counts),flush=True)
    save(OUT/"receiver-audit.json", dict(definition=
         "Distinct requests in the wing-passing menu. Credit the first other teammate before any opponent, "
         "within 45 ticks. Compare the heading when the key was pressed with the last observed heading before "
         "the passer first lost recorded possession. These observations do not identify the animation's kick frame.",
         groups=totals))


if __name__ == "__main__":
    main()
