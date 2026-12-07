"""Test what each defensive plan gains from this particular state after accounting for button preference."""
from collections import Counter, defaultdict
from statistics import mean

from choose_defensive_plan_by_description import ARMS, OUT as SCORES
from compare_clean_defenses import frozen_json
from hard_evals import check, read, signature
from learn_when_to_keep_defensive_run import summary
from match_store import save
from test_switch_when_teammate_is_closer import OUT as PRIOR, sources


OUT = SCORES/"state-preferences"


def examples(group, paths):
    folder = SCORES.parent/"challenger" if group == "public" else PRIOR/"archive-replays"
    rows = []
    for path in paths:
        m = read(folder/path.name)
        check(m["hashes"]["source"] == signature(path), "Stale goal labels")
        for event in m["events"]:
            t, seed = event["tick"], m["seed"]
            sample = read(SCORES/group/f"{seed}-{t}.json")
            values = sample["scores"]
            rating = None
            if values:
                check(len(values) == 4 and all(set(v) == set(ARMS) for v in values), "Incomplete plan scores")
                rating = {a:mean(v[a] for v in values) for a in ARMS}
            else:
                check(sample["usual"] == "w", "Missing rating for a distinct menu")
            rows.append(dict(seed=seed, tick=t, rating=rating, arms=event["arms"]))
    return rows


def prior_for(bank, exclude=None):
    by_seed = defaultdict(list)
    for ex in bank:
        if ex["seed"] != exclude and ex["rating"]:
            by_seed[ex["seed"]].append(ex["rating"])
    check(len(by_seed)>1, "Insufficient reference matches for action preferences")
    return {a:mean(mean(r[a] for r in rows) for rows in by_seed.values()) for a in ARMS}


def main():
    OUT.mkdir(exist_ok=True)
    fixtures = sources()
    frozen_json(OUT/"design.json", dict(source=signature(SCORES/"design.json"), targets=list(ARMS),
        method="For each plan subtract its usual mean token log probability, estimated with equal weight per "
               "public reference match. Exclude the current match throughout development and freeze public "
               "preferences for other archived games. The adjustment uses no replay outcomes. Keep the "
               "original action in a tie or duplicate menu. Require fewer goals conceded, no fewer goals "
               "scored or secure regains and at least three changed decisions in both sets."))
    bank = examples("public",fixtures["public"])
    frozen = prior_for(bank)
    reports = {}
    for group in ("public","archived"):
        rows = bank if group=="public" else examples(group,fixtures[group])
        by_seed = {s:prior_for(bank,s) for s in {r["seed"] for r in rows}} if group=="public" else {}
        choices = []
        for r in rows:
            prior = by_seed.get(r["seed"], frozen)
            scores = r["rating"]
            choices.append(max(ARMS,key=lambda a:scores[a]-prior[a]) if scores else "usual")
        v = summary(rows,choices)
        v["actions"] = Counter(choices)
        v["passed"] = (v["changed"]>=3 and v["after"]<v["before"] and v["goals"]>=v["original_goals"]
                       and v["regains"]>=v["original_regains"])
        reports[group] = v
        save(OUT/(group+"-choices.json"),[dict(seed=r["seed"],tick=r["tick"],choice=k) for r,k in zip(rows,choices,strict=True)])
        print(group,v,flush=True)
    save(OUT/"results.json",dict(sets=reports, reference=frozen, advance=all(v["passed"] for v in reports.values())))


if __name__ == "__main__":
    main()
