"""Measure first touches and final scores for paired, verified hard matches."""
from collections import Counter, defaultdict
import json

from match_analysis import score_totals
from match_store import load_match, save
from passing_reward import passing_stats
from review_loft_concessions import origin
from summarize_hard_defense_rl import compare
from test_hard_first_touch import EVAL, OUT, SEEDS


def first_goal_against(rows):
    for i, row in enumerate(rows):
        if row["state"]["score"][1]:
            return dict(frame=i, origin=origin(rows, i)["kind"])


def consequences(rows, i):
    """Follow actual choices after an identical-state fork, through at most one restart."""
    start = rows[i]["state"]
    next_states = [r["state"] for r in rows[i+1:i+101]]
    lost = outlet = False
    for state in next_states[:20]:
        if state["mode"] != "normal" or state["score"] != start["score"]:
            break
        team, owner = state["possession"]
        if team == 1:
            lost = True
            break
        if team == 0 and owner != start["active"]:
            outlet = True
    gf, ga = (b-a for a,b in zip(start["score"],next_states[-1]["score"],strict=True))
    return dict(quick_loss=lost, teammate=outlet, goals_for=gf, goals_against=ga)


def pair(group, seed, *, root=EVAL, before_mode="usual",after_mode="touch",tags=("hard_first_touch",)):
    games = {m:load_match(root/group/folder/f"match-{seed}.json")
             for m,folder in (("usual",before_mode),("touch",after_mode))}
    rows = {m:g["decisions"]+[dict(state=g["final_state"])] for m,g in games.items()}
    for m, g in games.items():
        assert g["finished"] and len(rows[m]) == 3002
    usage = defaultdict(Counter)
    for row in games["touch"]["decisions"]:
        menu = row.get("target_comparison",{})
        name = next((name for name in tags if name in menu),None)
        if name:
            phase=menu[name]
            assert row["reply"] in (menu["original"],menu["move"])
            assert row["state"]["score"][1] == 0
            counter = usage[name+"/"+phase+"/"+menu["kind"]]
            counter["offered"] += 1
            counter["chosen"] += row["reply"] == menu["move"]
    first = None
    for i,(before,after) in enumerate(zip(games["usual"]["decisions"],games["touch"]["decisions"],strict=True)):
        assert before["state"] == after["state"]
        if before["reply"] != after["reply"]:
            menu = after["target_comparison"]
            name=next(name for name in tags if name in menu)
            assert menu["original"] == before["reply"]
            first = dict(frame=i, kind=menu["kind"], phase=menu[name], menu=name,
                         before=before["action"], after=after["action"], 
                         outcomes={m:consequences(rs,i) for m,rs in rows.items()})
            break
    if first is None:
        assert games["usual"]["final_state"] == games["touch"]["final_state"]
    return dict(seed=seed, scores={m:g["score"] for m,g in games.items()}, first_change=first,
                passing={m:passing_stats(g) for m,g in games.items()},
                first_concession={m:first_goal_against(rs) for m,rs in rows.items()}, menus=usage)


def summarize(pairs):
    modes=("usual","touch")
    scores={m:[p["scores"][m] for p in pairs] for m in modes}
    first_changes=[p["first_change"] for p in pairs if p["first_change"]]
    usage=defaultdict(Counter)
    passes={m:Counter() for m in modes}
    for p in pairs:
        for kind, counts in p["menus"].items():
            usage[kind].update(counts)
        for m in modes:
            passes[m].update(p["passing"][m])
    return dict(stats={m:score_totals(s) for m,s in scores.items()},
                paired=compare(dict(usual=scores["usual"],trained=scores["touch"]),"usual"),
                games_with_menu=sum(bool(p["menus"]) for p in pairs), changed_games=len(first_changes),
                first_concession_origins={m:Counter(p["first_concession"][m]["origin"] for p in pairs
                                                    if p["first_concession"][m]) for m in modes},
                menus=usage, passing=passes,
                first_change_outcomes={m:dict(sum_counters(first_changes,m)) for m in modes})


def sum_counters(changes, mode):
    counts=Counter()
    for c in changes:
        counts.update(c["outcomes"][mode])
    return counts


def main():
    groups={}
    matches=[]
    for group,seeds in SEEDS.items():
        for mode in ("usual","touch"):
            verified=json.loads((EVAL/group/mode/"verified-decisions.json").read_text())
            assert {x["seed"] for x in verified} == set(seeds)
            assert len(verified)==len(seeds) and sum(x["verified_decisions"] for x in verified)==len(seeds)*3001
        pairs=[pair(group,s) for s in seeds]
        groups[group]=summarize(pairs)
        matches.extend(pairs)
    report=dict(summary=summarize(matches),groups=groups,matches=matches)
    save(OUT/"results.json",report)
    print(json.dumps(report["summary"],indent=2),flush=True)


if __name__ == "__main__":
    main()
