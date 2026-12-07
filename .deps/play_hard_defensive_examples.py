"""Test nearby defensive examples and the coaches' revision on paired hard fixtures from kickoff."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from random import Random
import shutil

from audit_pre_receipt_motion import SOURCE
from coach_defensive_examples import OUT as COACH,wait_for
from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import qualifies
from fit_crowded_regain_warning import LEDGER
from learn_hard_defensive_examples import OUT as STUDY
from match_analysis import score_totals
from match_store import load_match,save
from play_crowded_warning import read
from qualify_full_time_pass_value import play
from qualify_inkling import ROOT,file_hash
from report_hard_outlet_iteration import differences
from sampling_protocol import MENU_SUFFIX

OUT=STUDY/"full-hard-matches"


def plan():
    OUT.mkdir(exist_ok=True)
    spec=OUT/"design.json"
    if not spec.exists():
        used={int(p.stem[6:]) for p in (ROOT/"runs").rglob("match-*.json") if p.stem[6:].isdigit()}
        rng=Random("Hard defensive retrieval. Independently balanced new full-time opponents")
        seeds=[]
        while len(seeds)<80:
            n=rng.randrange(1000000,1900000000)
            if n not in used and n%2==len(seeds)%2:
                used.add(n);seeds.append(n)
        blocks={g:[sorted(seeds[i:i+20]),sorted(seeds[i+20:i+40])] for g,i in (("first",0),("second",40))}
        frozen_json(spec,dict(groups=blocks,original=file_hash(SOURCE/"player/features.json"),
            library=file_hash(STUDY/"model.json"),
            method="Full-game test independent of the paired replay gates. Compare the factual example context against the selected Inkling on forty unseen hard matches. Include the coached context only if its previously frozen held-out replay test passes. Qualify each player against the original independently for a second new forty: at least equal wins, clean wins and goal difference, no extra conceded, plus strictly more clean wins or fewer conceded. Promote only if both forty-game sets pass. If both qualify, choose the higher pooled clean wins, wins, then goal difference. No reference player selects live actions. Report paired fixture bootstrap intervals."))
    return read(spec)["groups"]


def profile(arm):
    base=SOURCE/"player"
    if arm=="current":return base
    p=OUT/(arm+"-player")
    p.mkdir(exist_ok=True)
    cfg=read(STUDY/"model.json")
    if arm=="coached":
        assert read(COACH/"decision.json")["advance"]
        cfg["initial_instruction"]=(COACH/"fable.txt").read_text().strip()+MENU_SUFFIX
    fs=read(base/"features.json")
    fs["lead_contact"]["recovery_example"]=cfg
    frozen_json(p/"features.json",fs)
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        if not (p/name).exists():shutil.copyfile(base/name,p/name)
        assert file_hash(base/name)==file_hash(p/name)
    return p


def assess(stage,arm,blocks,root=OUT):
    counts=Counter();pairs=[]
    for j,seeds in enumerate(blocks,1):
        folder=root/f"{stage}-{j}"
        for seed in seeds:
            name=f"match-{seed}.json"
            a,b=[load_match(folder/k/name) for k in ("current",arm)]
            for tick,r in enumerate(b["decisions"]):
                if tag:=r.get("recovery_example"):
                    counts["initial" if tag["launch"]==tick else "followup"]+=1
                    counts["reference_direction"]+=r["reply"]==tag["alternative"]
            for x,y in zip(a["decisions"],b["decisions"],strict=True):
                assert x["state"]==y["state"]
                if x["reply"]!=y["reply"]:
                    tag=y["recovery_example"]
                    assert x["reply"]==tag["original"] and y["reply"]==tag["alternative"]
                    counts["changed_games"]+=1
                    break
            else:assert a["score"]==b["score"]
            pairs.append(dict(seed=seed,current=a["score"],candidate=b["score"]))
    totals={k:score_totals([r[k] for r in pairs]) for k in ("current","candidate")}
    passed=bool(counts["changed_games"] and qualifies(totals["current"],totals["candidate"]))
    result=dict(totals=totals,pairs=pairs,counts=counts,passed=passed,
        uncertainty=differences([dict(current=r["current"],early_pass=r["candidate"]) for r in pairs]))
    frozen_json(root/(stage+"-"+arm+".json"),result)
    print(stage,arm,totals,counts,passed,flush=True)
    return result


def run(stage,arms,blocks):
    with ThreadPoolExecutor(len(arms)) as pool:
        tasks=[pool.submit(play,stage,arm,profile(arm),blocks,OUT) for arm in arms]
        for t in tasks:t.result()


def main():
    cohorts=plan()
    first=cohorts["first"]
    run("first",("current","factual"),first)
    reports={"factual":{"first":assess("first","factual",first)}}
    wait_for(COACH/"decision.json")
    if read(COACH/"decision.json")["advance"]:
        run("first",("coached",),first)
        reports["coached"]={"first":assess("first","coached",first)}
    eligible=[k for k,v in reports.items() if v["first"]["passed"]]
    if eligible:
        run("second",["current",*eligible],cohorts["second"])
        for k in eligible:reports[k]["second"]=assess("second",k,cohorts["second"])
    qualified=[k for k in eligible if reports[k]["second"]["passed"]]
    def rank(arm):
        pair=[r["candidate"] for v in reports[arm].values() for r in v["pairs"]]
        s=score_totals(pair)
        return s["clean_wins"],s["wins"],s["goals_for"]-s["goals_against"]
    winner=max(qualified,key=rank) if qualified else None
    result=dict(selected=winner,results={k:{g:r["totals"] for g,r in v.items()} for k,v in reports.items()})
    frozen_json(OUT/"decision.json",result)
    ledger=read(LEDGER/"selection.json")
    assert LEDGER/ledger["player"] in (SOURCE/"player",profile(winner) if winner else SOURCE/"player")
    if winner:
        p=profile(winner)
        ledger.update(player=str(p.relative_to(LEDGER)),prior_player=str((SOURCE/"player").relative_to(LEDGER)),
            feature_sha256=file_hash(p/"features.json"),selected="Defensive movement from comparable hard turnovers",
            reason="Improved clean wins or concessions without sacrificing wins or goal difference in two independent sets of forty hard games.",
            paired_report=str((OUT/"decision.json").relative_to(LEDGER)))
    ledger["latest_defensive_recovery"]=str((OUT/"decision.json").relative_to(LEDGER))
    save(LEDGER/"selection.json",ledger)
    print(result,flush=True)


if __name__=="__main__":main()
