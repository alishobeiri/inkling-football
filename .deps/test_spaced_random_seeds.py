"""Measure the frozen selected hard player on twenty new seeds drawn across the engine's seed range."""
from random import Random
from concurrent.futures import ProcessPoolExecutor
import sys

from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import OUT as CONFIRM,SOURCE
from fit_crowded_regain_warning import LEDGER
from match_analysis import score_totals
from match_store import save
from play_crowded_warning import read
from qualify_inkling import ROOT,file_hash
from test_carrier_only_contact import fixture_group

OUT=SOURCE/"random-seed-check"


def freeze():
    OUT.mkdir(exist_ok=True);manifest=OUT/"design.json";player=SOURCE/"player"
    if manifest.exists():
        d=read(manifest);assert d["sha"]==file_hash(player/"features.json");return d
    rng=Random("Inkling hard independent check, 2026-12-04")
    seeds=set()
    for n in range(20):
        while True:
            s=rng.randrange(1_000_000,1_900_000_000)
            if s%2==n%2 and s not in seeds:seeds.add(s);break
    used={int(f.stem.split("-")[-1]) for patt in ("match-*.json","progress-*.json","seed-*.json","seed-*.npz")
          for f in (ROOT/"runs").rglob(patt) if f.stem.split("-")[-1].isdigit()}
    for f in (ROOT/"runs/staged-reliability").glob("*/*/frozen.json"):used.update(read(f)["seeds"])
    assert seeds.isdisjoint(used)
    design=dict(seeds=sorted(seeds),sha=file_hash(player/"features.json"),method="Play all twenty previously unused hard seeds with the exact promoted policy, with ten even and ten odd seeds. Report every full-time result, win and clean-win rates, goal totals and whether all twenty were clean wins. These matches are entirely excluded from policy selection.")
    frozen_json(manifest,design);return design


def main():
    d=freeze()
    assert read(CONFIRM/"decision.json")["promoted"] and read(LEDGER/"selection.json")["feature_sha256"]==d["sha"]
    dest=OUT/"independent/selected"
    fixture_group((SOURCE/"player",dest,d["seeds"]))
    scores=read(dest/"summary.json")["scores"]
    result=dict(seeds=d["seeds"],scores=scores,totals=score_totals(scores),twenty_clean_wins=all(a>0 and not b for a,b in scores))
    save(OUT/"result.json",result);print(result["totals"],flush=True)


def goal_review():
    from collections import Counter
    from review_spaced_results import profile,summarize
    from trace_spaced_turnovers import trace
    dest=OUT/"independent/selected";paths=sorted(dest.glob("match-*.json"),key=lambda p:int(p.stem[6:]))
    assert len(paths)==20
    with ProcessPoolExecutor(2) as pool:
        games=list(pool.map(profile,paths));physical=[r for rs in pool.map(trace,paths) for r in rs]
    assert [r["score"] for r in games]==read(dest/"summary.json")["scores"]
    report=summarize(games)
    report["own_half_first_contacts"]=Counter(r["kind"] for r in physical if r["first"])
    assert sum(report["own_half_first_contacts"].values())==report["first_goal_origins"]["own_half_turnover"]
    save(OUT/"goal-review.json",report);print(report,flush=True)


def prior_comparison():
    d=freeze();prior=LEDGER/read(CONFIRM/"design.json")["base"]
    assert file_hash(prior/"features.json")==read(CONFIRM/"design.json")["profiles"][0]
    folder=OUT/"independent/prior"
    frozen_json(OUT/"comparison-design.json",dict(seeds=d["seeds"],selected=d["sha"],prior=file_hash(prior/"features.json"),
        reason="The independent selected policy won sixteen but kept only six clean wins. Run the exact pre-promotion player on every identical random seed to measure relative generalization. Retain this cohort as an independent readout and exclude it from choosing the policy."))
    fixture_group((prior,folder,d["seeds"]))
    a=read(folder/"summary.json")["scores"];b=read(OUT/"independent/selected/summary.json")["scores"]
    assert len(a)==len(b)==20
    result=dict(prior=score_totals(a),selected=score_totals(b),pairs=list(zip(d["seeds"],a,b,strict=True)))
    save(OUT/"comparison.json",result);print(result["prior"],result["selected"],flush=True)


if __name__=="__main__":
    if "--freeze" in sys.argv:freeze()
    elif "--goal-review" in sys.argv:goal_review()
    elif "--prior" in sys.argv:prior_comparison()
    else:main()
