"""Evaluate the held short-pass aim through complete paired medium fixtures."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import json
import shutil
import sys

from actual_pass_results import sample
from audit_referee_offsides import inspect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import play
from compare_hard_archives import first_changes
from compare_regain_matches import BASE
from match_store import load_match, save
from measure_offside_possession import fixture, metrics
from progressive_onside_outlet import SYSTEM
from test_held_outlet_aim import OUT as BRANCH
import subprocess

ORIGINAL = BRANCH / "full-matches"
LEAD_ONLY = "--two-goal-lead" in sys.argv
TAP_FIRST = "--tap-first" in sys.argv or LEAD_ONLY
if TAP_FIRST:
    from test_queued_onside_outlet import OUT as BRANCH
OUT = (BRANCH / "two-goal-lead" if LEAD_ONLY else BRANCH) / "full-matches"
SEEDS = {"development":list(range(17145,17165)), "confirmation":list(range(17165,17185))}


if LEAD_ONLY:
    SEEDS={"development":list(range(17185,17205)), "confirmation":list(range(17205,17225))}


def prepare():
    counts = [json.loads((BRANCH/(s+".json")).read_text())["counts"] for s in ("official","test_new")]
    a,b = (sum((Counter(c[k]) for c in counts),Counter()) for k in ("tap" if TAP_FIRST else "keep","usual"))
    assert a["offside"]<b["offside"] and a["named"]>b["named"] and a["gf"]>=b["gf"] and a["ga"]<=b["ga"] and a["owned_ticks"]>=b["owned_ticks"]
    player=OUT/"player"
    player.mkdir(parents=True,exist_ok=True)
    frozen_json(player/"features.json",dict(json.loads((BASE/"features.json").read_text()),
                                          progressive_onside_outlet=dict(system=SYSTEM, **({"tap_first":True} if TAP_FIRST else {}), **({"lead_cushion":2} if LEAD_ONLY else {}))))
    if LEAD_ONLY:
        frozen_json(OUT/"score-rule.json",dict(lead_cushion=2,rationale="The general passing cue traded concessions in close games. A two-goal lead makes the onside short pass a possession-management choice. Freeze this score condition and the original tap-first wording, then play on entirely new paired seeds. Use the same full-match passing, win and concession conditions as the preceding two candidates."))
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        if not (player/name).exists():shutil.copyfile(BASE/name,player/name)
        assert (player/name).read_bytes()==(BASE/name).read_bytes()
    frozen_json(OUT/"design.json",dict(seeds=SEEDS,method="Complete 11v11 medium matches at one native tick per action, the same frozen hosted model on the same seeds. Inspect every actual restart, count completed open-play pass requests, controlled possession and score. Verify the first changed choice on every changed fixture and reconstruct the saved candidate decisions from the host cache. Advance only with a genuine change, no fewer wins or clean wins, no more conceded, at least 90% of incumbent goals for, fewer attacking offsides and improvement in completion, possession share or spell length. Replicate on 20 different medium seeds before qualification."))
    return player


def audit(task):
    root,m,seed=task
    p=root/"medium"/m/f"match-{seed}.json"
    ref=root/"referee"/f"medium-{m}-match-{seed}.json"
    if not ref.exists():save(ref,inspect(p))
    entries=json.loads(ref.read_text())["offsides"]
    _,_,passes=sample((root,"medium",m,seed))
    _,_,_,poss=fixture((root,"medium",m,seed))
    return passes,poss,sum(e["awarded_to"] is None for e in entries)


def verify(stage):
    from verify_pass_review_matches import check
    root=OUT/stage
    for arm in ("outlet","usual"):
        if arm=="usual" and TAP_FIRST and not LEAD_ONLY and (root/"medium/usual").is_symlink():
            source=ORIGINAL/stage/"usual-verified.json"
            if source.exists() and not (root/"usual-verified.json").exists():
                (root/"usual-verified.json").symlink_to(source)
        dest=root/(arm+"-verified.json")
        ps=[root/"medium"/arm/f"match-{s}.json" for s in SEEDS[stage]]
        if not dest.exists():
            with ProcessPoolExecutor(max_workers=3) as pool:rows=list(pool.map(check,ps))
            assert sum(r["verified_decisions"] for r in rows)==3001*len(ps)
            save(dest,rows)


def run(stage):
    profile=prepare()
    if stage=="confirmation":assert json.loads((OUT/"development.json").read_text())["passed"]
    root=OUT/stage
    (root/"referee").mkdir(exist_ok=True,parents=True)
    if TAP_FIRST and not LEAD_ONLY:
        original=ORIGINAL/stage/"medium/usual"
        here=root/"medium/usual"
        if (original/"summary.json").exists() and not here.exists():
            here.parent.mkdir(exist_ok=True)
            here.symlink_to(original,target_is_directory=True)
        if here.is_symlink():
            for seed in SEEDS[stage]:
                ref=ORIGINAL/stage/"referee"/f"medium-usual-match-{seed}.json"
                dest=root/"referee"/ref.name
                if ref.exists() and not dest.exists():dest.symlink_to(ref)
    def one(arm,player):
        d=root/"medium"/arm
        if (d/"summary.json").exists():return json.loads((d/"summary.json").read_text())
        return play(d,"medium","usual",SEEDS[stage],"unused_frozen_comparison",None,None,None,player)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={arm:pool.submit(one,arm,player) for arm,player in (("usual",BASE),("outlet",profile))}
        scores={arm:job.result() for arm,job in jobs.items()}
    subprocess.run([str(Path(__file__).resolve().parents[1]/".football/bin/python"), __file__, "audit", stage,*(["--two-goal-lead"] if LEAD_ONLY else ["--tap-first"] if TAP_FIRST else [])],check=True)


def report(stage):
    root=OUT/stage
    scores={m:json.loads((root/"medium"/m/"summary.json").read_text()) for m in ("usual","outlet")}
    changes=first_changes(root/"medium/usual",root/"medium/outlet",SEEDS[stage])
    choices=Counter()
    for seed in SEEDS[stage]:
        g=load_match(root/"medium/outlet"/f"match-{seed}.json")
        for row in g["decisions"]:
            meta=row.get("outlet_check")
            if meta:
                name="opening" if "opened" in meta else "follow"
                choices[name]+=1;choices[name+"_changed"]+=meta["original"]!=row["reply"]
        for e in changes:
            if e["seed"]==seed:
                meta=g["decisions"][e["tick"]]["outlet_check"]
                # An unchanged first button can still establish an intention that changes its next action.
                assert meta["original"]==e["before"]
    passing={}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for arm in scores:
            items=list(pool.map(audit,[(root,arm,s) for s in SEEDS[stage]]))
            p=sum((a for a,_,_ in items),Counter());z=sum((b for _,b,_ in items),Counter())
            passing[arm]=dict(offsides=p["all_offsides"],unassigned_offsides=sum(u for _,_,u in items),
                pass_requests=p["pass_requests"],completed=p["reached_teammate"],
                completion_pct=100*p["reached_teammate"]/p["pass_requests"],**metrics(z))
    a,b=scores["outlet"],scores["usual"];p,q=passing["outlet"],passing["usual"]
    passed=(bool(changes) and a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"] and
        a["goals_against"]<=b["goals_against"] and 10*a["goals_for"]>=9*b["goals_for"] and
        p["offsides"]<q["offsides"] and any(p[k]>q[k] for k in ("completion_pct","share_pct","mean_spell_s")))
    save(OUT/(stage+".json"),dict(passed=passed,scores=scores,passing=passing,changes=changes,choices=choices))
    print(stage,passed,[(k,[scores[k][v] for v in ("wins","clean_wins","goals_for","goals_against")],passing[k]) for k in scores],flush=True)
    verify(stage)


if __name__=="__main__":
    if sys.argv[1]=="audit":report(sys.argv[2])
    else:run(sys.argv[1])
