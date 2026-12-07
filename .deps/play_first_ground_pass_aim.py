"""Evaluate turning before the pass, from kickoff, in independently drawn hard matches."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from random import Random
import shutil

from audit_pre_receipt_motion import SOURCE
from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import qualifies
from first_ground_pass_aim import SYSTEM
from fit_crowded_regain_warning import LEDGER
from match_analysis import score_totals
from match_store import load_match, save
from play_crowded_warning import read
from probe_first_ground_pass_aim import OUT as BRANCH
from qualify_full_time_pass_value import play
from qualify_inkling import ROOT, file_hash
from report_hard_outlet_iteration import differences

OUT = BRANCH / "full-hard-matches"


def plan():
    base = SOURCE / "player"
    dest = OUT / "player"
    dest.mkdir(parents=True, exist_ok=True)
    fs = read(base / "features.json")
    fs["lead_contact"]["first_ground_pass_aim"] = dict(system=SYSTEM)
    frozen_json(dest / "features.json", fs)
    for name in ("sampler-checkpoint.txt", "tactics.txt"):
        if not (dest/name).exists():
            shutil.copyfile(base/name, dest/name)
        assert file_hash(base/name) == file_hash(dest/name)
    hashes = [file_hash(p/"features.json") for p in (base,dest)]
    spec = OUT / "design.json"
    if not spec.exists():
        used = {int(p.stem[6:]) for p in (ROOT/"runs").rglob("match-*.json") if p.stem[6:].isdigit()}
        rng = Random("Fresh hard fixtures for passing immediately or turning before the first pass input")
        seeds = []
        while len(seeds) < 80:
            seed = rng.randrange(10**6, 1900000000)
            if seed not in used and seed % 2 == len(seeds) % 2:
                used.add(seed)
                seeds.append(seed)
        groups = {n:[sorted(seeds[i:i+20]),sorted(seeds[i+20:i+40])] for n,i in (("first",0),("second",40))}
        frozen_json(spec, dict(groups=groups, profiles=hashes, branches=read(BRANCH/"decision.json"),
            method="A separate prospective full-match test. The branch criterion failed on the second cohort by one net goal. Across both sets the turn removed every concession (three), maintained goals scored (eighteen), and lowered home giveaways from 27 to 22. Compare the same player and deployed choice on 40 new hard fixtures balanced by kickoff. Advance only with equal or more wins, clean wins and goal difference, equal or fewer conceded, and strictly better clean wins or concessions. Require the same again on the second independent forty for promotion. Use actual hosted actions and verify every native tick."))
    design = read(spec)
    assert design["profiles"] == hashes
    return base,dest,design["groups"]


def evaluate(stage, blocks, base, candidate):
    profiles = {"current":base, "turn":candidate}
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(play,stage,arm,profile,blocks,OUT) for arm,profile in profiles.items()]
        for job in jobs:
            job.result()
    counts = Counter()
    pairs = []
    for j,seeds in enumerate(blocks,1):
        folder = OUT/f"{stage}-{j}"
        for seed in seeds:
            scores = {}
            games = {}
            for arm in profiles:
                games[arm] = load_match(folder/arm/f"match-{seed}.json")
                scores[arm] = games[arm]["score"]
            for r in games["turn"]["decisions"]:
                if tag := r.get("first_ground_pass_aim"):
                    if "turn" in tag:
                        counts["initial_choices"] += 1
                        counts["turns"] += r["reply"] == tag["turn"]
                    else:
                        counts["pass_rechecks"] += 1
                        counts["pass_after_turn"] += r["reply"] == "p"
            for a,b in zip(games["current"]["decisions"],games["turn"]["decisions"],strict=True):
                assert a["state"] == b["state"]
                if a["reply"] != b["reply"]:
                    assert a["reply"] == "p" and b["reply"] == b["first_ground_pass_aim"]["turn"]
                    counts["different_matches"] += 1
                    break
            else:
                assert scores["current"] == scores["turn"]
            pairs.append(dict(seed=seed,**scores))
    totals = {k:score_totals([r[k] for r in pairs]) for k in profiles}
    passed = bool(counts["different_matches"] and qualifies(totals["current"],totals["turn"]))
    report = dict(pairs=pairs, totals=totals, choices=counts, passed=passed,
        paired_uncertainty=differences([dict(current=r["current"],early_pass=r["turn"]) for r in pairs]))
    frozen_json(OUT/(stage+".json"),report)
    print(stage,totals,counts,passed,flush=True)
    return report


def main():
    base,dest,cohorts = plan()
    reports = {}
    for stage,blocks in cohorts.items():
        report = evaluate(stage,blocks,base,dest)
        reports[stage] = report["totals"]
        if not report["passed"]:
            break
    promoted = stage == "second" and report["passed"]
    result = dict(promoted=promoted, results=reports)
    frozen_json(OUT/"decision.json",result)
    ledger = read(LEDGER/"selection.json")
    assert LEDGER/ledger["player"] in (base,dest)
    if promoted:
        ledger.update(player=str(dest.relative_to(LEDGER)),prior_player=str(base.relative_to(LEDGER)),
                      feature_sha256=file_hash(dest/"features.json"),selected="Turn towards a safer outfielder before the first ground pass",
                      reason="Raised clean wins or reduced concessions while preserving wins and goal difference on each of two fresh sets of forty hard games.",
                      paired_report=str((OUT/"decision.json").relative_to(LEDGER)))
    ledger["latest_initial_pass_aim"] = str((OUT/"decision.json").relative_to(LEDGER))
    save(LEDGER/"selection.json",ledger)


if __name__ == "__main__":
    main()
