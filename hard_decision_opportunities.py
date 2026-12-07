"""How often can one of the actual buttons avoid a bad outcome from the same state?"""
from collections import Counter

from hard_evals import TRIALS, check, read


SOURCE = TRIALS/"defender-trailing-ball-v1/full-matches-reassess-duel-speed"
DRILLS = {
    "Pressured reception": ("receiving-under-pressure/turn-or-ground-pass", "loss", "2 s turnover"),
    "Contested first touch": ("turnovers-before-the-first-goal/first-touch-speed", "lost_before_secured", "loss before secure control"),
    "Unmarked central run": ("unopposed-carrier", "shot", "opponent shot"),
    "Covering the shooting lane": ("unopposed-carrier/goal-side-cover", "shot", "opponent shot"),
    "Own-half free kick": ("free-kick-receivers/ground-or-lob", "lost_before_secured", "loss before secure control"),
}


def offered(drill,e,pick):
    if drill=="Pressured reception":
        return e["buttons"], e["usual"], pick["key"]
    if drill=="Own-half free kick":
        return ("usual","ground"), "usual", {"p":"ground","h":"usual"}[pick["key"]]
    if drill=="Unmarked central run":
        return ("usual","controlled","teammate"), "usual", pick["choice"]
    if drill=="Covering the shooting lane":
        return (e["usual"],e["heading"]), e["usual"], pick["key"]
    return (("usual","release") if e["menu"] else ("usual",)), "usual", pick["choice"]


def assess(arms, keys, usual, picked, metric):
    check(picked in keys and usual in keys, "Decision does not appear in its original menu")
    bad = {k:bool(arms[k][metric]) for k in keys}
    changed_outcome = len(set(bad.values()))>1
    actual = arms[picked]
    gf,ga = ("goals_for","goals_against") if "goals_for" in actual else ("scored","conceded")
    missed = changed_outcome and bad[picked]
    safer = any(not bad[k] and arms[k][gf]>=actual[gf] and arms[k][ga]<=actual[ga] for k in keys)
    return dict(positions=1, multiple_buttons=int(len(keys)>1), responsive=int(changed_outcome),
                all_bad=int(all(bad.values())), all_good=int(not any(bad.values())),
                usual_good=int(changed_outcome and not bad[usual]), picked_good=int(changed_outcome and not bad[picked]),
                chance_good=(sum(not v for v in bad.values())/len(keys) if changed_outcome else 0),
                missed=int(missed), missed_no_goal_cost=int(missed and safer),
                rescued=int(bad[usual] and not bad[picked]), introduced=int(not bad[usual] and bad[picked]))


def results():
    rows = []
    for name,(folder,metric,label) in DRILLS.items():
        base = SOURCE/folder
        for group in ("public","archived"):
            card=base/(group+"-result.json")
            answers=base/(group+"-choices.json")
            if not (card.is_file() and answers.is_file()):
                continue
            games = [read(p) for p in sorted((base/group).glob("match-*.json"))]
            check(len(games)==read(card)["matches"],"Incomplete decision opportunity evaluation")
            raw = read(answers)
            picks = {(p["seed"],p["tick"]):p for p in raw}
            check(len(picks)==len(raw),"Duplicate choice")
            counts = Counter()
            contributing = set()
            for game in games:
                for e in game["events"]:
                    pick = picks.pop((game["seed"],e["tick"]))
                    keys,usual,chosen = offered(name,e,pick)
                    c = assess(e["arms"],keys,usual,chosen,metric)
                    counts.update(c)
                    if c["responsive"]:
                        contributing.add(game["seed"])
            check(not picks,"Choice without an observed decision")
            rows.append(dict(drill=name,group=group,metric=label,matches=len(games),different_matches=len(contributing),
                             counts=counts,path=card.relative_to(TRIALS)))
    return rows


def markdown(rows, table):
    if not rows:
        return []
    lines=["","## When did the available button change the outcome?","",
           "Each row replays the buttons Inkling actually saw from the identical native state, then holds later "
           "inputs fixed. A decision counts as sensitive when at least one offered button avoided the listed "
           "outcome and another produced it. The choice columns count successes on those sensitive decisions. "
           "The random column is the expected count under uniform choice from the same menu.",""]
    tiles=[["Situation","Fixtures","Outcome to avoid","Positions","Sensitive (matches)","Usual choice",
            "Inkling choice","Random","Missed without goal cost"],
           ["---","---","---","---:","---:","---:","---:","---:","---:"]]
    for r in rows:
        c=r["counts"]
        tiles.append([f'[{r["drill"]}]({r["path"]})',r["group"],r["metric"],c["positions"],
                      f'{c["responsive"]} ({r["different_matches"]})',c["usual_good"],c["picked_good"],
                      f'{c["chance_good"]:.1f}',c["missed_no_goal_cost"]])
    return lines+table(tiles)+["","A missed opportunity without goal cost had an alternative that also preserved "
        "goals for and against within the replay window. These short continuations can overlap. Full-match "
        "comparisons let Inkling react to the subsequent state and determine which prompt advances."]
