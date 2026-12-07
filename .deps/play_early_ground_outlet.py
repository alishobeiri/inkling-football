"""Qualify the learned early passing context on complete hard matches with verified hosted decisions."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from random import Random
import shutil,sys
from audit_pre_receipt_motion import groups,SOURCE
from check_pass_before_challenge import OUT as RELEASE
from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import qualifies
from early_ground_outlet import consider
from fit_carrier_turnover_value import OUT as CARRY
from fit_safe_ground_outlet import OUT as RETAINED
from fit_crowded_regain_warning import LEDGER
from match_store import load_match,save
from match_analysis import score_totals
from play_crowded_warning import read
from probe_early_ground_outlet import OUT as FORKS,setup_offer,SYSTEM
from qualify_inkling import ROOT,file_hash
from test_carrier_only_contact import fixture_group

OUT=RETAINED/"full-matches"
def prepare():
    OUT.mkdir(exist_ok=True);base=SOURCE/"player";new=OUT/"player";new.mkdir(exist_ok=True)
    c=read(CARRY/"model.json");r=read(RETAINED/"model.json")
    fs=read(base/"features.json");cfg=dict(system=SYSTEM,carry=c["chosen"],carry_cut=c["cut"],release=read(RELEASE/"heads.json")["chosen"],
                                          retained=r["chosen"],retained_cut=r["cut"])
    fs["lead_contact"]["early_ground_outlet"]=cfg;frozen_json(new/"features.json",fs)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        if not (new/name).exists():shutil.copyfile(base/name,new/name)
        assert file_hash(new/name)==file_hash(base/name)
    assert all(read(FORKS/(group+".json"))["passed"] for group in ("second","random"))
    if not (OUT/"design.json").exists():
        known={int(p.stem[6:]) for p in (ROOT/"runs").rglob("match-*.json") if p.stem[6:].isdigit()}
        rng=Random("Early retained passing outlet, hard 11v11 fully independent")
        allseeds=[]
        while len(allseeds)<80:
            s=rng.randrange(1000000,1900000000)
            if s not in known and s not in allseeds and s%2==len(allseeds)%2:allseeds.append(s)
        cohorts={k:[sorted(allseeds[i:i+20]),sorted(allseeds[i+20:i+40])] for k,i in (("screen",0),("repeat",40))}
        frozen_json(OUT/"design.json",dict(cohorts=cohorts,base=str(base.relative_to(LEDGER)),
            profiles=[file_hash(p/"features.json") for p in (base,new)],method="Test the exact earlier short passing prompt that improved possession on both reactive replay cohorts. Evaluate it at its first qualifying occasion per spaced carrier sample, up to full time minus 15 s, using only past and current game information. No forced pass or future state. Require no fewer wins, clean wins or net goals, no extra concessions, and a strict clean-win or goals-against improvement in each of two disjoint paired 40-match hard samples. If the first is inconclusive, retain the incumbent."))
    return base,new,cfg
def contract_job(job):
    group,p,cfg=job;g=load_match(p);rs=g["decisions"];hist=[];live=dict(g,decisions=hist)
    recorded=setup_offer(p,group);c=Counter()
    for i,row in enumerate(rs[:-150]):
        hist.append(row.copy())
        result=consider(live,i,row["reply"],cfg)
        expected=recorded(rs,i,row["reply"],None)
        assert result==expected,(g["seed"],i,result,expected)
        if result:c.update(offers=1)
    return c
def contract(cfg):
    d=OUT/"context-verification.json"
    if d.is_file():return
    gs=groups()
    with ProcessPoolExecutor(4) as pool:
        result={k:sum(pool.map(contract_job,[(k,p,cfg) for p in gs[k]]),Counter()) for k in ("second","random")}
    assert all(v["offers"]>=read(FORKS/(k+".json"))["opportunities"] for k,v in result.items())
    save(d,dict(groups=result,matches=100));print("Verified live and archived offer text and eligibility",result,flush=True)
def stage(name,base,new):
    design=read(OUT/"design.json");jobs=[];arms={"current":base,"early_pass":new};pairs=[];counts=Counter()
    for j,seeds in enumerate(design["cohorts"][name],1):
        jobs.extend((profile,OUT/f"{name}-{j}"/arm,seeds) for arm,profile in arms.items())
    with ThreadPoolExecutor(4) as pool:list(pool.map(fixture_group,jobs))
    for j,seeds in enumerate(design["cohorts"][name],1):
        for seed in seeds:
            paths={a:OUT/f"{name}-{j}"/a/f"match-{seed}.json" for a in arms}
            games={a:load_match(p) for a,p in paths.items()};a,b=[g["decisions"] for g in games.values()]
            tags=[r for r in b if r.get("early_ground_outlet")];counts.update(offers=len(tags),passes=sum(r["reply"]=="p" for r in tags))
            for r,s in zip(a,b,strict=True):
                assert r["state"]==s["state"]
                if r["reply"]!=s["reply"]:
                    assert s["early_ground_outlet"]["original"]==r["reply"]=="6" and s["reply"]=="p"
                    counts.update(changed_games=1);break
            else:assert games["current"]["score"]==games["early_pass"]["score"]
            pairs.append(dict(seed=seed,**{a:g["score"] for a,g in games.items()}))
    totals={a:score_totals([r[a] for r in pairs]) for a in arms}
    result=dict(totals=totals,usage=counts,pairs=pairs,passed=bool(counts["changed_games"] and qualifies(*totals.values())))
    frozen_json(OUT/(name+".json"),result);print(name,totals,counts,result["passed"],flush=True);return result
def main():
    base,new,cfg=prepare();contract(cfg)
    if "--prepare" in sys.argv:return
    a=stage("screen",base,new);b=stage("repeat",base,new) if a["passed"] else None
    chosen=bool(b and b["passed"]);report=dict(promoted=chosen,screen=a["totals"],repeat=b["totals"] if b else None)
    frozen_json(OUT/"selection.json",report)
    selection=read(LEDGER/"selection.json");assert LEDGER/selection["player"] in (base,new)
    if chosen:
        selection.update(player=str(new.relative_to(LEDGER)),prior_player=str(base.relative_to(LEDGER)),feature_sha256=file_hash(new/"features.json"),
            selected="Pass early when a teammate is likely to keep the ball",reason="Increased clean wins or reduced conceded goals while preserving wins and goal difference in both independent full hard-match trials.",
            paired_report=str((OUT/"selection.json").relative_to(LEDGER)))
    selection["latest_early_passing"]=str((OUT/"selection.json").relative_to(LEDGER));save(LEDGER/"selection.json",selection)
if __name__=="__main__":main()
