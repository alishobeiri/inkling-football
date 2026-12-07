"""Can Inkling keep a clean sheet by seeing how fast its defender is closing the challenger?"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from random import Random
import json,shutil,sys
from audit_pre_receipt_motion import OUT as STUDY,groups,SOURCE
from compare_clean_defenses import frozen_json
from crowded_regain import choice
from fit_crowded_regain_warning import LEDGER
from match_store import load_match,save
from match_analysis import score_totals
from play_crowded_warning import read
from qualify_inkling import ROOT,file_hash
from test_carrier_only_contact import fixture_group
from confirm_spaced_clean_results import qualifies

OUT=STUDY/"full-matches"

def prepare():
    OUT.mkdir(parents=True,exist_ok=True);base=SOURCE/"player";new=OUT/"player";new.mkdir(exist_ok=True)
    fs=read(base/"features.json");cfg=fs["lead_contact"]["crowded_warning"];cfg["show_closing_motion"]=True
    frozen_json(new/"features.json",fs)
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        if not (new/name).exists():shutil.copyfile(base/name,new/name)
        assert file_hash(new/name)==file_hash(base/name)
    if not (OUT/"design.json").exists():
        known={int(p.stem[6:]) for p in (ROOT/"runs").rglob("match-*.json") if p.stem[6:].isdigit()}
        rng=Random("Inkling hard closing motion study, independent 80")
        seeds=[]
        while len(seeds)<80:
            v=rng.randrange(1000000,1900000000)
            if v not in known and v not in seeds and v%2==len(seeds)%2:seeds.append(v)
        cohorts={stage:[sorted(seeds[t:t+20]),sorted(seeds[t+20:t+40])] for stage,t in (("screen",0),("repeat",40))}
        frozen_json(OUT/"design.json",dict(cohorts=cohorts,profiles=[file_hash(p/"features.json") for p in (base,new)],
            method="Both players choose every native action through the same Inkling 2 Mini policies. At an already eligible warning, if the controlled defender is running toward the challenger, show the closing speed and the projected body, ball and challenger ordering for both existing choices. Only the user message changes. Run forty paired fresh hard games. For promotion, require no less wins, clean wins or net goals, no extra conceded, and strictly more clean wins or fewer goals conceded. Repeat on forty more unused random hard seeds."))
    return base,new

def contract():
    base,new=prepare()
    configs=[read(p/"features.json")["lead_contact"]["crowded_warning"] for p in (base,new)]
    counts=Counter();example=None
    for p in groups()["screen"]:
        g=load_match(p);rows=g["decisions"]
        for i,r in enumerate(rows):
            if tag:=r.get("crowded_warning"):
                a,b=[choice(rows,i,tag["original"],cfg) for cfg in configs]
                assert a[1]==b[1]==tag
                if a[0]!=b[0]:
                    assert "current stride" in b[0]
                    if example is None:example=dict(seed=g["seed"],tick=i,ordinary=a[0],with_motion=b[0])
                counts.update(offered=1,changed_text=a[0]!=b[0])
    assert counts["changed_text"]>10 and counts["changed_text"]<counts["offered"]
    save(OUT/"context-check.json",dict(counts=counts,example=example));print(dict(counts),flush=True)

def stage(name,base,new):
    d=read(OUT/"design.json");arms={"current":base,"motion":new}
    jobs=[];paths={}
    for j,seeds in enumerate(d["cohorts"][name],1):
        paths[j]={a:OUT/f"{name}-{j}"/a for a in arms}
        for a,p in arms.items():jobs.append((p,paths[j][a],seeds))
    with ThreadPoolExecutor(4) as pool:list(pool.map(fixture_group,jobs))
    pairs=[];usage=Counter()
    for j,seeds in enumerate(d["cohorts"][name],1):
        for seed in seeds:
            games={a:load_match(path/f"match-{seed}.json") for a,path in paths[j].items()}
            a,b=[g["decisions"] for g in games.values()]
            for i,(r,s) in enumerate(zip(a,b,strict=True)):
                assert r["state"]==s["state"]
                if r["reply"]!=s["reply"]:
                    assert r["crowded_warning"]==s["crowded_warning"]
                    tag=s["crowded_warning"]
                    old,new2=[choice(b,i,tag["original"],g["features"]["lead_contact"]["crowded_warning"]) for g in games.values()]
                    assert old[1]==new2[1] and old[0]!=new2[0]
                    usage.update(changed_games=1);break
            else:assert games["current"]["score"]==games["motion"]["score"]
            pairs.append(dict(seed=seed,current=games["current"]["score"],motion=games["motion"]["score"]))
    totals={a:score_totals([r[a] for r in pairs]) for a in arms}
    gated=bool(usage["changed_games"] and qualifies(totals["current"],totals["motion"]))
    result=dict(totals=totals,changed_games=usage["changed_games"],pairs=pairs,passed=gated)
    frozen_json(OUT/(name+".json"),result);print(name,totals,usage,gated,flush=True);return result
def main():
    base,new=prepare();contract()
    if "--prepare" in sys.argv:return
    a=stage("screen",base,new);b=stage("repeat",base,new) if a["passed"] else None
    selected=bool(b and b["passed"])
    frozen_json(OUT/"selection.json",dict(promoted=selected,screen=a["totals"],repeat=b["totals"] if b else None))
    current=read(LEDGER/"selection.json");assert LEDGER/current["player"] in (base,new)
    if selected:
        current.update(player=str(new.relative_to(LEDGER)),prior_player=str(base.relative_to(LEDGER)),
            selected="Read the defender's closing speed and challenge line before a contested regain",feature_sha256=file_hash(new/"features.json"),
            reason="Met full-match clean-win, wins, goals against and net-goal criteria on two disjoint forty-seed hard sets.",
            paired_report=str((OUT/"selection.json").relative_to(LEDGER)))
    current.update(latest_pre_receipt_motion=str((OUT/"selection.json").relative_to(LEDGER)),pre_receipt_audit=str((STUDY/"report.json").relative_to(LEDGER)))
    save(LEDGER/"selection.json",current)
if __name__=="__main__":main()
