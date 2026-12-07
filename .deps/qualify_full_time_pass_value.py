"""Compare a match-return prompt against the incumbent from kickoff on fresh hard fixtures."""
from concurrent.futures import ThreadPoolExecutor
import shutil
import sys

from audit_pre_receipt_motion import SOURCE
from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import qualifies
from finish_forward_pass_returns import OUT as ROLLS
from fit_crowded_regain_warning import LEDGER
from learn_forward_loft import OUT as LOFT
from learn_smoothed_pass_returns import OUT as SMOOTH
from match_analysis import score_totals
from match_store import load_match,save
from play_closing_motion import OUT as MOTION
from play_early_ground_outlet import OUT as GROUND
from play_crowded_warning import read
from qualify_inkling import file_hash
from rank_passes_at_full_time import OUT as DIRECT
from test_carrier_only_contact import fixture_group

OUT=ROLLS/"full-hard-matches"


def plan():
    OUT.mkdir(exist_ok=True)
    cohorts={"screen":read(GROUND/"design.json")["cohorts"]["repeat"],"confirmation":read(MOTION/"design.json")["cohorts"]["repeat"]}
    seeds=sum(cohorts["screen"]+cohorts["confirmation"],[])
    assert len(set(seeds))==len(seeds)==80
    frozen_json(OUT/"design.json",dict(cohorts=cohorts,incumbent=file_hash(SOURCE/"player/features.json"),
        selection="Select between direct and half-bootstrapped full-time pass values on the preallocated tuning returns only, prior to reading any prospective comparison. Give priority to the preregistered eligibility criteria, then per-fixture utility. Test the winning model on forty fresh hard matches even if retrospective evidence is weak. Show the forecast in a two-button context only for positive-model eligible forward lofts. Offer at most once per thirty seconds, sample each whole simulated second, and retain all of Inkling's other decisions. Verify all 3,001 native states and actual hosted replies per game. To promote require no lower wins, clean wins or goal difference, no extra conceded, and strictly better clean wins or fewer concessions on both new forties."))
    return cohorts


def player():
    base=SOURCE/"player";dest=OUT/"player";dest.mkdir(exist_ok=True)
    contenders=[]
    for name,p in (("direct",DIRECT),("smoothed",SMOOTH)):
        m=read(p/"model.json");contenders.append((m["tuning_qualified"],m["tuning"]["utility_per_fixture"],name,m))
    _,_,name,m=max(contenders,key=lambda x:x[:3])
    student=read(LOFT/"model.json")
    fs=read(base/"features.json")
    fs["lead_contact"]["forward_pass_value"]=dict(head=m["head"],cut=m["cut"],opportunity=student["chosen"],opportunity_cut=student["cut"])
    frozen_json(dest/"features.json",fs)
    frozen_json(OUT/"choice.json",dict(selected=name,tune=m["tuning"],profile=file_hash(dest/"features.json")))
    for f in ("sampler-checkpoint.txt","tactics.txt"):
        if not (dest/f).exists():shutil.copyfile(base/f,dest/f)
        assert file_hash(dest/f)==file_hash(base/f)
    return dest


def play(stage,arm,profile,seeds,root=OUT):
    jobs=[]
    for j,s in enumerate(seeds,1):
        dest=root/f"{stage}-{j}"/arm
        if (dest/"verified-decisions.json").is_file():
            verified=read(dest/"verified-decisions.json")
            assert sorted(v["seed"] for v in verified if v["verified_decisions"]==3001)==s
            assert file_hash(dest/"features.json")==file_hash(profile/"features.json")
        else:jobs.append((profile,dest,s))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(fixture_group,jobs))


def compare(stage,seeds,root=OUT,baseline=OUT,baseline_stage=None):
    pairs=[];offers=changes=lofts=0
    for j,group in enumerate(seeds,1):
        for seed in group:
            group_name=f"{stage}-{j}";name=f"match-{seed}.json"
            a=load_match(baseline/f"{baseline_stage or stage}-{j}"/"current"/name)
            b=load_match(root/group_name/"value"/name)
            assert a["seed"]==b["seed"]==seed
            tags=[r for r in b["decisions"] if r.get("forward_pass_value")]
            offers+=len(tags)
            assert all(r["reply"] in ("6","h") for r in tags)
            lofts+=sum(r["reply"]=="h" for r in tags)
            for x,y in zip(a["decisions"],b["decisions"],strict=True):
                assert x["state"]==y["state"]
                if x["reply"]!=y["reply"]:
                    assert y.get("forward_pass_value") and x["reply"]=="6" and y["reply"]=="h"
                    changes+=1;break
            else:assert a["score"]==b["score"]
            pairs.append(dict(seed=seed,current=a["score"],value=b["score"],
                              offers=len(tags),lofts=sum(r["reply"]=="h" for r in tags)))
    totals={k:score_totals([r[k] for r in pairs]) for k in ("current","value")}
    good=bool(changes and qualifies(*totals.values()))
    report=dict(totals=totals,pairs=pairs,offers=offers,lofts=lofts,kept_carry=offers-lofts,changed_games=changes,passed=good)
    frozen_json(root/(stage+".json"),report);print(stage,totals,changes,good,flush=True)
    return good


def main():
    cohorts=plan()
    if "--baseline" in sys.argv:
        play("screen","current",SOURCE/"player",cohorts["screen"]);return
    profile=player()
    results={}
    for stage,seeds in cohorts.items():
        play(stage,"current",SOURCE/"player",seeds);play(stage,"value",profile,seeds)
        passed=compare(stage,seeds)
        results[stage]=read(OUT/(stage+".json"))["totals"]
        if not passed:break
    promoted=stage=="confirmation" and passed
    decision=dict(promoted=promoted,results=results,profile=file_hash(profile/"features.json"))
    frozen_json(OUT/"decision.json",decision)
    selected=read(LEDGER/"selection.json")
    base=SOURCE/"player"
    assert LEDGER/selected["player"] in (base,profile)
    if promoted:
        selected.update(player=str(profile.relative_to(LEDGER)),prior_player=str(base.relative_to(LEDGER)),
                        feature_sha256=decision["profile"],selected="Full-time value of a forward pass",
                        reason="Improved clean wins or goals conceded while preserving wins and goal difference on two independent groups of forty hard fixtures.",
                        paired_report=str((OUT/"decision.json").relative_to(LEDGER)))
    selected["latest_pass_value"]=str((OUT/"decision.json").relative_to(LEDGER))
    save(LEDGER/"selection.json",selected)


if __name__=="__main__":main()
