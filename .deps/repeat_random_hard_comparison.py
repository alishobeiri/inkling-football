"""Adjudicate the conflicting clean-win results on a newly frozen random sample of forty hard fixtures."""
from concurrent.futures import ThreadPoolExecutor
from random import Random
import sys

from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import OUT as CONFIRM,SOURCE
from fit_crowded_regain_warning import LEDGER
from match_analysis import score_totals
from match_store import save
from play_crowded_warning import read
from qualify_inkling import ROOT,file_hash
from test_carrier_only_contact import fixture_group
from test_spaced_random_seeds import OUT as PREVIOUS

OUT=PREVIOUS/"repeat-40"


def freeze():
    OUT.mkdir(exist_ok=True);manifest=OUT/"design.json"
    if manifest.exists():return read(manifest)
    a=read(PREVIOUS/"comparison.json")
    assert a["prior"]["clean_wins"]>a["selected"]["clean_wins"] and read(CONFIRM/"decision.json")["promoted"]
    rng=Random("Inkling second independent hard sample, December 2026")
    seeds=set()
    for n in range(40):
        while True:
            s=rng.randrange(1_000_000,1_900_000_000)
            if s not in seeds and s%2==n%2:seeds.add(s);break
    known={int(f.stem.split("-")[-1]) for patt in ("match-*.json","progress-*.json","seed-*.json","seed-*.npz")
           for f in (ROOT/"runs").rglob(patt) if f.stem.split("-")[-1].isdigit()}
    for f in (ROOT/"runs/staged-reliability").glob("*/*/frozen.json"):known.update(read(f)["seeds"])
    assert not seeds.intersection(known)
    evens=sorted(n for n in seeds if n%2==0);odds=sorted(seeds-set(evens))
    groups={k:sorted(evens[i:i+10]+odds[i:i+10]) for k,i in (("first",0),("second",10))}
    design=dict(groups=groups,profiles=read(CONFIRM/"design.json")["profiles"],
        method="Both versions play all forty random hard seeds. Equalise starting side across the two blocks of twenty. The first random twenty are excluded from this comparison. If the old player wins at least as often, keeps at least as many clean wins, concedes no more and has at least the same goal difference, with strictly more clean wins or fewer concessions, revert to it because the independent random twenty also favoured it. If the new player satisfies the same four criteria, retain it and record replication. Otherwise retain the prospectively selected player and report the mixed result including both random groups.")
    frozen_json(manifest,design);return design


def dominates(a,b):
    return a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"] and a["goals_against"]<=b["goals_against"] and a["goals_for"]-a["goals_against"]>=b["goals_for"]-b["goals_against"] and (a["clean_wins"]>b["clean_wins"] or a["goals_against"]<b["goals_against"])


def main():
    d=freeze();players={"prior":LEDGER/read(CONFIRM/"design.json")["base"],"spaced":SOURCE/"player"}
    assert [file_hash(p/"features.json") for p in players.values()]==d["profiles"]
    with ThreadPoolExecutor(4) as pool:
        jobs=[pool.submit(fixture_group,(p,OUT/stage/arm,seeds)) for stage,seeds in d["groups"].items() for arm,p in players.items()]
        for job in jobs:job.result()
    scores={a:[s for g in d["groups"] for s in read(OUT/g/a/"summary.json")["scores"]] for a in players}
    totals={a:score_totals(rows) for a,rows in scores.items()};prior,spaced=totals.values()
    verdict="reverted" if dominates(prior,spaced) else "replicated" if dominates(spaced,prior) else "mixed"
    previous=read(PREVIOUS/"comparison.json")["pairs"]
    combined={arm:score_totals([r[i] for r in previous]+scores[arm]) for arm,i in (("prior",1),("spaced",2))}
    result=dict(verdict=verdict,totals=totals,random_60=combined,scores=scores)
    frozen_json(OUT/"result.json",result)
    ledger=read(LEDGER/"selection.json")
    if verdict=="reverted":
        ledger.update(player=str(players["prior"].relative_to(LEDGER)),prior_player=str(players["spaced"].relative_to(LEDGER)),
            feature_sha256=d["profiles"][0],selected="Pre-contact movement context while protecting a clean lead",
            reason="The prior context won the independent random 20-match comparison and satisfied the four prespecified criteria on 40 additional random seeds.",paired_report=str((OUT/"result.json").relative_to(LEDGER)))
    ledger["latest_random_comparison"]=str((OUT/"result.json").relative_to(LEDGER))
    save(LEDGER/"selection.json",ledger);print(verdict,totals,combined,flush=True)


if __name__=="__main__":
    if "--freeze" in sys.argv:freeze()
    else:main()
