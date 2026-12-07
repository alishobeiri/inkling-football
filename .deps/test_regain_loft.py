"""Offer a learned loft option only where the alternative first touch transferred in native replays."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from audit_new_qualifications import audit
from defensive_switch import SWITCH_RULES
from fit_regain_loft import OUT
from inspect_reference_regains import OUT as REFERENCE
from match_analysis import score_totals
from match_store import save
from own_half_possessions import own_half_outcomes
from regain_loft import briefing
from replay_pressured_kicks import kick_outcome
from sampling_protocol import MENU_SUFFIX
from test_central_regain import BASE
from test_regain_distribution import read
from test_restart_flight import fixtures,qualification,twenty_clean_wins

SYSTEM=("You are the outfielder who just regained the ball. Our goal is on the left. A nearby "
        "opponent can reach you while you prepare a ground pass. Consider lifting the ball beyond "
        "that challenge if the aim is safe. Choose one displayed button.\n"+SWITCH_RULES+MENU_SUFFIX)


def transfer(stage):
    read(REFERENCE/"two-buttons"/(stage+".json"))
    totals={m:Counter() for m in ("usual","button")}
    for p in (REFERENCE/"two-buttons"/stage).glob("seed-*.json"):
        for r in json.loads(p.read_text())["records"]:
            if r["facts"]["key"]!="h":
                continue
            for m,c in totals.items():
                o=r["outcomes"][m]
                c.update(cases=1,**{k:o[k] for k in ("early_giveaway","exit","ga","gf")})
    return totals


def play(stage,mode,seeds,estimate):
    fs=json.loads((BASE/"features.json").read_text())
    observed=dict(fs,regain_loft=dict(system=SYSTEM,estimate=estimate))
    scores=[]
    territory,choices=Counter(),Counter()
    for g in fixtures(OUT/stage/mode,observed if mode=="loft" else fs,seeds):
        scores.append(g["score"])
        territory.update(own_half_outcomes(g))
        probe=dict(g,features=observed)
        rows=g["decisions"]
        for i,r in enumerate(rows[:-150]):
            cue=briefing(probe,i)
            if not cue:
                continue
            if mode=="loft":
                assert r["reply"] in cue[1]
            choices.update(cases=1,loft=r["reply"]=="h",**kick_outcome([e["state"] for e in rows[i:i+151]]))
    return dict(**score_totals(scores),territory=territory,choices=choices)


if __name__=="__main__":
    report=read(OUT/"forecast.json")
    assert report["usable"]
    stages=dict(development=list(range(13751,13771)),confirmation=list(range(13771,13811)))
    save(OUT/"match-design.json",dict(seeds=stages,system=SYSTEM,method="Cue the loft only where the "
         "frozen classifier estimates at least 55% probability that the reference would choose it on this "
         "own-half regain. First check the actual reference-loft subset of both replay cohorts for fewer "
         "early giveaways or more controlled exits with no extra concessions. Trials compare the same "
         "hosted player with and without the cue, using no external player at inference. Require no "
         "regression in wins, clean wins, or goals against and at least 90% of goals scored, plus a strict "
         "improvement in clean wins or concessions before advancing."))
    native={s:transfer(s) for s in ("development","confirmation")}
    save(OUT/"native-loft-cases.json",native)
    print("native",native,flush=True)
    passed=all((a:=v["button"])["ga"]<=(b:=v["usual"])["ga"] and
               (a["early_giveaway"]<b["early_giveaway"] or a["exit"]>b["exit"]) for v in native.values())
    if not passed:
        save(OUT/"decision.json",dict(stopped="native loft cases"))
    else:
        for stage,seeds in stages.items():
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs={m:pool.submit(play,stage,m,seeds,report["config"]) for m in ("regular","loft")}
                a,b=jobs["loft"].result(),jobs["regular"].result()
            passed=(a["choices"]["loft"]>0 and a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"]
                    and a["goals_against"]<=b["goals_against"] and a["goals_for"]>=.9*b["goals_for"]
                    and (a["goals_against"]<b["goals_against"] or a["clean_wins"]>b["clean_wins"]))
            save(OUT/(stage+".json"),dict(loft=a,regular=b,passed=passed))
            print(stage,a,b,passed,flush=True)
            if not passed:
                save(OUT/"decision.json",dict(stopped=stage))
                break
        else:
            folder,result=qualification(OUT/"confirmation/loft","medium")
            audit(folder,BASE,"paired-original-receiver")
            save(OUT/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
            if result["passed"] and twenty_clean_wins(result["scores"]):
                qualification(folder,"hard")
