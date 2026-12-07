"""Use recovery demonstrations while a clean sheet is possible, then restore the original tactics."""
from concurrent.futures import ThreadPoolExecutor
from random import Random
import shutil

from compare_clean_defenses import frozen_json
from fit_crowded_regain_warning import LEDGER
from match_analysis import score_totals
from match_store import load_match, save
from play_crowded_warning import read
from play_hard_defensive_examples import OUT as INITIAL, profile
from qualify_full_time_pass_value import play
from qualify_inkling import ROOT, file_hash
from replicate_hard_recovery import OUT as REPEAT, successful
from report_hard_outlet_iteration import differences

OUT=INITIAL/"only-while-clean"


def player():
    src=profile("factual")
    dest=OUT/"player"
    dest.mkdir(exist_ok=True,parents=True)
    cfg=read(src/"features.json")
    cfg["lead_contact"]["recovery_example"]["only_while_clean"]=True
    frozen_json(dest/"features.json",cfg)
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        if not (dest/name).exists():
            shutil.copyfile(src/name,dest/name)
        assert file_hash(dest/name)==file_hash(src/name)
    return dest


def plan():
    dest=player()
    spec=OUT/"design.json"
    if not spec.exists():
        used={int(p.stem[6:]) for p in (ROOT/"runs").rglob("match-*.json") if p.stem[6:].isdigit()}
        rng=Random("Guarding the clean sheet while allowing an attacking comeback on hard")
        fresh=[]
        while len(fresh)<80:
            n=rng.randrange(10**6,1900000000)
            if n not in used and n%2==len(fresh)%2:
                fresh.append(n)
                used.add(n)
        frozen_json(spec,dict(player=file_hash(dest/"features.json"),
            new=[sorted(fresh[j:j+20]) for j in range(0,80,20)],
            method="On all 120 previously played hard seeds, offer the exact same recovery example until the opposition scores once. After that return to the original player. This must reproduce every action and state of the always-on example player until the first goal against and preserve its clean wins identically. Require at least the original wins and goals for, strictly more clean wins and fewer conceded. If this passes, play all 80 reserved new hard matches with both players, applying the same rule again. The earlier 120 are development for this new variant. Only the eighty new paired fixtures can confirm it."))
    design=read(spec)
    assert design["player"]==file_hash(dest/"features.json")
    return design["new"]


def assess(stage,blocks,reference,reference_stage,with_factual):
    pairs=[]
    for j,seeds in enumerate(blocks,1):
        initial=reference/f"{reference_stage}-{j}"
        guarded=OUT/f"{stage}-{j}/guarded"
        for seed in seeds:
            fn=f"match-{seed}.json"
            g=load_match(guarded/fn)
            a=load_match(initial/"current"/fn)
            assert a["seed"]==g["seed"]==seed
            assert all(not z.get("recovery_example") for z in g["decisions"] if z["state"]["score"][1]>0)
            entry=dict(seed=seed,current=a["score"],candidate=g["score"])
            for x,y in zip(a["decisions"],g["decisions"],strict=True):
                assert x["state"]==y["state"]
                if x["reply"]!=y["reply"]:
                    tag=y["recovery_example"]
                    assert x["reply"]==tag["original"] and y["reply"]==tag["alternative"]
                    break
            else:
                assert a["score"]==g["score"]
            if with_factual:
                b=load_match(initial/"factual"/fn)
                for x,y in zip(b["decisions"],g["decisions"],strict=True):
                    assert x["state"]==y["state"]
                    if x["state"]["score"][1]:
                        break
                    assert x["reply"]==y["reply"]
                else:
                    assert b["score"]==g["score"]
                assert (b["score"][1]==0)==(g["score"][1]==0)
                entry["always"]=b["score"]
            pairs.append(entry)
    return pairs


def result(pairs):
    assert len({r["seed"] for r in pairs})==len(pairs)
    scores={k:score_totals([r[k] for r in pairs]) for k in ("current","candidate")}
    out=dict(totals=scores,passed=successful(scores),pairs=pairs,
        intervals=differences([dict(current=r["current"],early_pass=r["candidate"]) for r in pairs]))
    if "always" in pairs[0]:
        other=score_totals([r["always"] for r in pairs])
        assert other["clean_wins"]==scores["candidate"]["clean_wins"]
        out["always"]=other
    return out


def main():
    new=plan()
    original=read(INITIAL/"design.json")["groups"]["first"]
    repeats=read(REPEAT/"design.json")["groups"]
    cohorts=[("initial",original,INITIAL,"first"),("repeat-a",repeats["first"],REPEAT,"first"),
             ("repeat-b",repeats["second"],REPEAT,"second")]
    dest=player()
    with ThreadPoolExecutor(3) as pool:
        jobs=[pool.submit(play,s,"guarded",dest,blocks,OUT) for s,blocks,_,_ in cohorts]
        for j in jobs:
            j.result()
    old=result([r for s,blocks,ref,rs in cohorts for r in assess(s,blocks,ref,rs,True)])
    frozen_json(OUT/"historical.json",old)
    print("Prior 120",old["totals"],old["always"],old["passed"],flush=True)
    confirmation=None
    if old["passed"]:
        cohorts=[("new-a",new[:2]),("new-b",new[2:])]
        with ThreadPoolExecutor(4) as pool:
            jobs=[pool.submit(play,s,arm,src,blocks,OUT) for s,blocks in cohorts
                  for arm,src in (("current",profile("current")),("guarded",dest))]
            for j in jobs:
                j.result()
        confirmation=result([r for s,blocks in cohorts for r in assess(s,blocks,OUT,s,False)])
        frozen_json(OUT/"prospective.json",confirmation)
        print("New 80",confirmation["totals"],confirmation["passed"],flush=True)
    promoted=bool(confirmation and confirmation["passed"])
    frozen_json(OUT/"decision.json",dict(promoted=promoted,prior_120=old["totals"],
        prior_intervals=old["intervals"],new_80=confirmation["totals"] if confirmation else None,
        new_intervals=confirmation["intervals"] if confirmation else None))
    ledger=read(LEDGER/"selection.json")
    assert LEDGER/ledger["player"] in (profile("current"),dest)
    if promoted:
        ledger.update(player=str(dest.relative_to(LEDGER)),prior_player=str(profile("current").relative_to(LEDGER)),
            feature_sha256=file_hash(dest/"features.json"),selected="Defensive recovery examples until the first goal against",
            reason="Improved clean wins and goals against while maintaining wins and scoring on 120 earlier and 80 new paired hard matches.",
            paired_report=str((OUT/"decision.json").relative_to(LEDGER)))
    ledger["latest_clean_sheet_recovery"]=str((OUT/"decision.json").relative_to(LEDGER))
    save(LEDGER/"selection.json",ledger)


if __name__=="__main__":
    main()
