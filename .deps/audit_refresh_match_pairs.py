"""Check what changed at the first differing button and how it affected the next possession."""
from collections import Counter
import json
import sys

from match_store import load_match, save
from measure_clean_lead_context import measure
from render_lead_contact_replay import outcome
from test_contact_refresh import OUT, STAGES


def inspect_pair(original, changed):
    a, b = original["decisions"], changed["decisions"]
    for i, (before, after) in enumerate(zip(a, b, strict=True)):
        assert before["state"] == after["state"], (original["seed"], i)
        if before["reply"] == after["reply"]:
            continue
        state = before["state"]
        tags = [r.get("lead_contact") for r in (before, after)]
        assert any(tags)
        base = [tag["original"] if tag else r["reply"] for tag, r in zip(tags, (before, after))]
        assert base[0] == base[1]
        recent_fresh = [r["state"]["active"] for r in b[max(0,i-17):i] if r.get("lead_contact")]
        name = "different_defender" if recent_fresh else "scoreless" if not state["score"][0] else "changed_cue_timing"
        if tags[0] and not tags[1]:
            name = "previous_refresh_shifted_timing"
        n = min(80, len(a)-1-i)
        return dict(tick=i, score=state["score"], controlled=state["active"], reason=name, buttons=[before["reply"],after["reply"]],
                    after=[outcome(rows,i,n) for rows in (a,b)], complete_window=n==80)
    assert original["final_state"] == changed["final_state"]


def analyze(stage):
    study = json.loads((OUT / (stage+".json")).read_text())
    arms = list(study["totals"])
    start = STAGES[stage]
    stats = {name: Counter() for name in arms}
    pair_info = {arm: [] for arm in arms[1:]}
    for j in range(40):
        folder = OUT / (stage+("-a" if j<20 else "-b"))
        paths = {a: folder / a / f"match-{start+j}.json" for a in arms}
        games = {a: load_match(p) for a, p in paths.items()}
        for a, path in paths.items():
            stats[a].update(measure(path)["counts"])
        for a in arms[1:]:
            first = inspect_pair(games["current"], games[a])
            pair_info[a].append(dict(seed=start+j, first=first))
    summaries = {}
    for a, details in pair_info.items():
        tallies = Counter()
        for row in details:
            if (f := row["first"]):
                tallies[f["reason"]] += 1
                if f["complete_window"]:
                    tallies["matched_windows"] += 1
                    for name, details in zip(("old","new"), f["after"]):
                        tallies[name+"_secured_within_four_seconds"] += int(details["secure"])
                        tallies[name+"_conceded_within_eight_seconds"] += details["ga"]
            else:
                tallies["identical_match"] += 1
        summaries[a] = tallies
    save(OUT / (stage+"-trajectories.json"), dict(all_match_counts=stats, first_differences=summaries, games=pair_info))
    print(stage, json.dumps(summaries), flush=True)


if __name__ == "__main__":
    analyze(sys.argv[1])
