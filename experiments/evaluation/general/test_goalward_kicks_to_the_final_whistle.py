"""Compare the selected Hard player with its goalward-kick context from kickoff through full time."""
from functools import partial
from pathlib import Path
import sys
from time import sleep

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from goalward_kick_context import choose_kick
from hard_eval_metrics import comparison
from hard_evals import check, identity, read, signature
from match_store import save
from study_second_defender import LEDGER
from test_counterattack_outlet_context import cached_player
from test_kicks_while_running_at_our_goal import PARENT, engine


OUT = PARENT / "goalward-kick-full-development"
RANKED, LOFT = "ranked-goalward-kick-replays", "goalward-loft-risk-replays"


def main():
    OUT.mkdir(exist_ok=True)
    selected = LEDGER / read(LEDGER / "selection.json")["player"]
    check(identity(selected) == identity(PARENT / "players/current"), "Unexpected incumbent")
    frozen_json(OUT / "design.json", dict(source=identity(selected), fixtures=read(PARENT / "design.json")["screen"],
        policy_selection="Advance a replay-qualified policy. Prefer keeper-specific loft wording only if it "
        "concedes fewer goals overall and no more on either replay set than the qualified general wording. "
        "Break ties in favour of the general wording. Compare against the selected incumbent on all 40 public "
        "Hard fixtures through the final whistle. Keep the original 3001 verified hosted decisions for fixtures "
        "with no eligible kicks. For the rest, replay the verified prefix and play the full suffix with hosted "
        "responses at every decision. Replay every suffix observation a second time with the actual chosen inputs. "
        "Use the usual paired full-match advancement criteria. Any promotion still requires fresh validation."))
    while not all((PARENT / k / "decision.json").is_file() for k in (RANKED, LOFT)):
        sleep(5)
    candidates = [k for k in (RANKED, LOFT) if read(PARENT / k / "decision.json")["advance"]]
    if not candidates:
        save(OUT / "decision.json", dict(advance=False, reason="Both replay gates missed"))
        return
    choice = candidates[0]
    if len(candidates) == 2:
        values = {k: [r["totals"]["candidate"]["goals_against"] for r in
                       (read(PARENT / k / "results.json")[group] for group in ("public", "separate"))] for k in candidates}
        if sum(values[LOFT]) < sum(values[RANKED]) and all(a <= b for a,b in zip(values[LOFT], values[RANKED])):
            choice = LOFT
    frozen_json(OUT / "policy.json", dict(chosen=choice,
        context_sha256=signature(Path(__file__).resolve().parents[1] / "goalward_kick_context.py")))
    records = []
    for i, seeds in enumerate(read(OUT / "design.json")["fixtures"], 1):
        folder = PARENT / f"screen-{i}" / "current"
        cache = cached_player(folder)
        try:
            records += collect([folder / f"match-{s}.json" for s in seeds], "public", cache, OUT, __file__)
        finally:
            cache.db.close()
            for c in cache.specialists.values():
                c.db.close()
    check(len(records) == 40 and all(r["decisions"] == 3001 for r in records), "Incomplete public full-match series")
    report = comparison(records)
    save(OUT / "scorecard.json", report)
    print(choice, report["totals"], report["passed"], flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        spec = read(OUT / "policy.json")
        check(spec["context_sha256"] == signature(Path(__file__).resolve().parents[1] / "goalward_kick_context.py"),
              "Frozen goalward-kick context changed")
        engine(Path(sys.argv[2]), sys.argv[3], OUT, ranked=True, full_match=True,
               select_kick=partial(choose_kick, describe_loft=spec["chosen"] == LOFT))
    else:
        main()
