"""Let Inkling compare passing now with turning to a clearer outlet before requesting the kick."""
from pathlib import Path
import sys

from audit_pre_receipt_motion import groups
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from first_ground_pass_aim import SYSTEM, offer
from match_store import save
from play_crowded_warning import read
from play_outlet_each_reception import OUT as PASS
import probe_incoming_receiver_policy as reactive

OUT = PASS / "aim-before-ground-pass"
def main():
    OUT.mkdir(exist_ok=True)
    fixtures = groups()
    frozen_json(OUT / "design.json", dict(system=SYSTEM, fixtures={k:[p.name for p in fixtures[k]] for k in ("screen", "second")},
        method="On the original player, compare its first short pass during open play with turning to a different onside outfielder before requesting a kick. Require current lane or receiver space under two metres or an offside forecast, at least two metres to the challenger and a one-metre lane improvement. Re-read the target on the next tick, then let Inkling decide whether to pass. Independently replay thirty seconds from the same native position, including all scorelines. On each disjoint set of forty hard matches require at least five changes, fewer home giveaways or higher goal difference, with no worse goal difference, giveaways or goals against."))
    profile = fixtures["screen"][0].parent
    cache = DecisionCache(CACHE, "", (profile / "sampler-checkpoint.txt").read_text().strip())
    config = read(profile / "features.json")["passing_target_comparison"]
    for name in ("hard_defense_rl", "receipt_outlet"):
        if sampler := config.get(name, {}).get("sampler"):
            message = config[name + "_system"]
            cache.specialists[message] = DecisionCache(CACHE, message, sampler)
    try:
        reports = {}
        for stage in ("screen", "second"):
            cases = collect(fixtures[stage], stage, cache, OUT, __file__)
            counts = {a:{k:sum(r["arms"][a][k] for r in cases) for k in ("gf","ga","own_half_loss","outlet","advanced","followups")}
                      for a in ("current","read")}
            changed = sum(r["chosen"] != "p" for r in cases)
            a,b = counts.values()
            net = (b["gf"]-b["ga"]) - (a["gf"]-a["ga"])
            passed = (changed >= 5 and net >= 0 and b["ga"] <= a["ga"] and b["own_half_loss"] <= a["own_half_loss"]
                      and (net > 0 or b["own_half_loss"] < a["own_half_loss"]))
            reports[stage] = dict(opportunities=len(cases), turns=changed, totals=counts, passed=passed)
            save(OUT / (stage + ".json"), reports[stage])
            print(stage, reports[stage], flush=True)
        save(OUT / "decision.json", dict(eligible=all(z["passed"] for z in reports.values()), groups=reports))
    finally:
        cache.db.close()
        for other in cache.specialists.values():
            other.db.close()


def audit_contacts(stages):
    from collections import Counter
    from concurrent.futures import ProcessPoolExecutor
    from verify_forward_outlet_contacts import one

    fixtures = groups()
    for stage in stages:
        turns = read(OUT / (stage + ".json"))["turns"]
        (OUT / "physical" / stage).mkdir(parents=True, exist_ok=True)
        paths = fixtures[stage]
        with ProcessPoolExecutor(3) as pool:
            events = [r for batch in pool.map(one, [(p,stage,OUT,4) for p in paths]) for r in batch if r["chosen"] != "p"]
        assert len(events) == turns
        arms = {}
        for arm in ("current", "read"):
            counts = Counter()
            for r in events:
                z = r["arms"][arm]
                k, n, first = z["kick"], z["after_kick"], z["first"]
                counts.update(ground_kicks=int(k is not None), ground_reached_teammate=int(bool(n and not n["side"])),
                              turned_to_receiver_got_pass=int(bool(n and not n["side"] and n["shirt"] == r["receiver"])),
                              first_other_touch_opponent=int(bool(first and first["side"])))
            arms[arm] = dict(counts)
        report = dict(turns=turns, arms=arms)
        save(OUT / ("actual-passes-" + stage + ".json"),report)
        print(stage, report, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        reactive.HORIZON = 300
        reactive.engine(Path(sys.argv[2]), sys.argv[3], OUT, SYSTEM, offer, ongoing=True,
                        model_path=OUT/"design.json", observe_possession=True, observe_progress=True,
                        possession_ticks=50, before_first_concession=False)
    elif "--contacts" in sys.argv:
        audit_contacts(sys.argv[2:] or ("screen", "second"))
    else:
        main()
