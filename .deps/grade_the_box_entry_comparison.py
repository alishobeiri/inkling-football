"""Measure the actual two-move prompt from the incumbent's positions on repeated five-second replays."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from box_entry_read import SYSTEM, observation, opening, proposed
from check_reference_footwork_in_our_box import OUT as REFERENCE
from compare_clean_defenses import frozen_json
from evaluate_inkling import DecisionCache
from hard_evals import CACHE, check, read, signature, verified_game
from match_store import save
from play_the_box_entry_comparison import TRIAL
from replay_box_entry_choices import fixtures
from replay_defensive_footwork_at_box_entry import OUT as NATIVE
from train_box_entry_footwork import counts


OUT = TRIAL / "five-second-replays"


def inspect(path, group, cache, config):
    seed = int(path.stem[6:])
    native,reference = read(NATIVE/group/path.name),read(REFERENCE/group/path.name)
    check(native["source"]==reference["source"]==signature(path),"Different replay sources")
    game = verified_game(path.parent,seed)
    rows = game["decisions"]
    features = dict(game["features"],box_entry_read=config)
    memory = {}
    ticks = [i for i,r in enumerate(rows[:len(rows)-49]) if opening(memory,i,r["state"])]
    samples,choices = [],[]
    for t,e,r in zip(ticks,native["events"],reference["events"],strict=True):
        usual = rows[t]["reply"]
        check(e["tick"]==r["tick"]==t and e["usual"]==r["usual"]==usual,"Different native box entry")
        alternative = proposed(rows,t,usual,features)
        check(alternative==r["imitation"],"Different public-state suggestion")
        key = usual
        if alternative!=usual:
            prompt = observation(rows[t]["state"],(usual,alternative),features["defend_wide_delivery"]["approach_model"])
            key = cache.choose(prompt)
            check(key in (usual,alternative),"Third input in the hosted comparison")
        samples.append(dict(usual=usual,outcomes=e["arms"]))
        choices.append(dict(seed=seed,tick=t,usual=usual,suggested=alternative,inkling=key))
    return samples,choices


def main():
    groups = fixtures()
    player = TRIAL/"players/challenger"
    features = read(player/"features.json")
    cache = DecisionCache(CACHE,SYSTEM,(player/"sampler-checkpoint.txt").read_text().strip())
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(candidate=signature(player/"features.json"),full_match=signature(TRIAL/"experiment.json"),
        code=signature(Path(__file__)),method="Use exactly the full-match production prompt on the original "
        "positions from both Hard development groups. Compare the hosted answer, automatically taking every "
        "suggestion, and the original action. Hold the subsequent native inputs fixed for five seconds. "
        "Full matches are graded separately on their own trajectories."))
    try:
        for group in ("public","archived"):
            with ThreadPoolExecutor(3) as pool:
                results = list(pool.map(lambda path:inspect(path,group,cache,features["box_entry_read"]),groups[group]))
            samples = [s for ss,_ in results for s in ss]
            choices = [c for _,cs in results for c in cs]
            scores = {name:counts(samples,[c[name] for c in choices]) for name in ("usual","suggested","inkling")}
            save(OUT/(group+"-choices.json"),choices)
            save(OUT/(group+"-result.json"),scores)
            print(group,scores,flush=True)
    finally:
        cache.db.close()


if __name__=="__main__":
    main()
