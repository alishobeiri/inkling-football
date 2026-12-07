"""Learn one observable condition for preferring a loft using paired responsive trajectories."""
from collections import Counter
from math import dist
from pathlib import Path
from time import sleep

from compare_clean_defenses import frozen_json
from hard_evals import check, read, signature
from hard_restart_comparisons import METRICS, ROOT
from match_store import save
from shot_preparation import M, metres
from trace_the_sprint_players_matches import OUT as TRACES, load, trace_path


OUT = ROOT / "ranked-by-position"
# Pre-decision quantities, with football distances rounded to ordinary coaching thresholds.
CUTS = (("depth", 25), ("depth", 40), ("forward_gap", 5), ("forward_gain", 10),
        ("support_gap", 10), ("support_distance", 10), ("support_gain", 0), ("lead", 0))


def features(s, e):
    ball = metres(s["ball"])
    forward, support = (metres(s["ours"][e[k]]) for k in ("forward", "outlet"))
    others = [metres(p) for p, on in zip(s["theirs"],s["theirs_active"]) if on]
    return dict(depth=M+ball[0], forward_gap=min(dist(forward, p) for p in others),
                forward_gain=forward[0]-ball[0], support_gap=min(dist(support, p) for p in others),
                support_distance=dist(support, ball), support_gain=support[0]-ball[0],
                lead=s["score"][0]-s["score"][1])


def prefers_loft(e, rule):
    if rule is None:
        return False
    return (e["features"][rule["field"]] > rule["threshold"]) == rule["above"]


def difference(e):
    a, b = e["usual"], e["reacting"]
    return a["scored"]-a["conceded"]-b["scored"]+b["conceded"]


def fit(events):
    """Give each eligible fixture equal weight. Keep ground unless several fixtures support a change."""
    freq = Counter(e["seed"] for e in events)
    best, largest_gain = None, .05
    for field, threshold in CUTS:
        for above in (False,True):
            rule = dict(field=field,threshold=threshold,above=above)
            picked, rest = [], []
            for e in events:
                (picked if prefers_loft(e,rule) else rest).append(e)
            if any(len(rows)<8 or len({e["seed"] for e in rows})<4 for rows in (picked,rest)):
                continue
            if sum(e["usual"]["conceded"]-e["reacting"]["conceded"] for e in picked)>0:
                continue
            net_by_fixture = Counter()
            for e in picked:
                net_by_fixture[e["seed"]] += difference(e)
            if sum(v>0 for v in net_by_fixture.values()) < 2:
                continue
            gain = sum(difference(e)/freq[e["seed"]] for e in picked) / len(freq)
            if gain > largest_gain:
                best, largest_gain = rule, gain
    return best


def grade(events, rules):
    totals = {k:Counter() for k in ("always_ground","always_loft","ranked")}
    for e in events:
        loft = prefers_loft(e,rules[e["seed"]])
        for name, arm in (("always_ground","reacting"),("always_loft","usual"),("ranked","usual" if loft else "reacting")):
            totals[name].update({k: e[arm][k] for k in METRICS})
            totals[name]["lofts"] += arm=="usual"
    a,b = totals["always_ground"],totals["ranked"]
    passed = (b["scored"]-b["conceded"] > a["scored"]-a["conceded"] and b["conceded"]<=a["conceded"]
              and b["lost_before_secured"]<=a["lost_before_secured"])
    return dict(positions=len(events), matches_with_opportunities=len(rules), arms=totals, passed=passed)


def rows(group,paths):
    while not (ROOT/(group+"-result.json")).exists():
        sleep(5)
    events = []
    for f in paths:
        p = Path(f)
        packet = read(ROOT/group/p.name.replace("match-","seed-"))
        if packet["records"]:
            trace = load(trace_path(group,p))
            for e in packet["records"]:
                check(e["seed"]==trace["seed"] and e["score"]==trace["states"][e["tick"]]["score"],"Wrong source state")
                events.append(dict(e,features=features(trace["states"][e["tick"]],e)))
    return events


def main():
    OUT.mkdir(exist_ok=True)
    groups = read(TRACES/"design.json")["fixtures"]
    check({Path(p).name for p in groups["public"]}.isdisjoint(Path(p).name for p in groups["archived"]),
          "Ranking validation fixtures overlap training")
    frozen_json(OUT/"design.json",dict(source=signature(ROOT/"design.json"),code=signature(Path(__file__)),cuts=[list(c) for c in CUTS],
        method="Develop on public after seeing aggregate responsive outcomes. Fit at most one threshold on "
        "pre-kick observations with both branches played by the same responsive incumbent. Assessment on "
        "public leaves out the entire match of the decision. Freeze one rule on public before opening "
        "responsive archived outcomes. Compare with always ground and always loft. To qualify require higher "
        "twelve-second goal difference, no more concessions and no more early turnovers than always ground."))
    public = rows("public",groups["public"])
    seeds = {e["seed"] for e in public}
    rules = {seed:fit([e for e in public if e["seed"] != seed]) for seed in sorted(seeds)}
    model = fit(public)
    frozen_json(OUT/"rule.json",{"rule":model})
    r = grade(public,rules)
    save(OUT/"public-result.json",dict(**r,rule_by_held_out_match=rules))
    print("public",model,r,flush=True)
    archived = rows("archived",groups["archived"])
    validation = grade(archived,{e["seed"]:model for e in archived})
    save(OUT/"archived-result.json",validation)
    print("archived",validation,flush=True)


if __name__ == "__main__":
    main()
