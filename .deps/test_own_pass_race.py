"""Test Inkling's reaction to a threatened own-half pass after control switches to the receiver."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from audit_new_qualifications import audit
from defensive_switch import SWITCH_RULES
from fit_own_pass_race import OUT
from match_analysis import score_totals
from match_store import save
from pass_reception_race import briefing,probability,race,source
from sampling_protocol import MENU_SUFFIX
from test_central_regain import BASE
from test_restart_flight import fixtures,qualification,twenty_clean_wins

SYSTEM=("You control one player. Our goal is on the left. Your teammate has already passed and "
        "control has switched to you. Look at where the ball is going. If you can get there, meet "
        "the pass before the opponent. If they are clearly first, defend the route from their touch "
        "to our goal. Choose one displayed button.\n"+SWITCH_RULES+MENU_SUFFIX)


def play(stage,mode,seeds,config,folder=OUT,system=SYSTEM):
    base=json.loads((BASE/"features.json").read_text())
    fs=base
    if mode!="regular":
        feature=dict(system=system,forecast=config)
        if mode in ("coached","coached_high"):
            feature["inside_cover"]=True
            feature["min_risk"]=.25 if mode=="coached" else .5
        fs=dict(base,pass_reception_race=feature)
    counts,scores=Counter(),[]
    for g in fixtures(folder/stage/mode,fs,seeds):
        rows=g["decisions"]
        scores.append(g["score"])
        for i,r in enumerate(rows):
            s=r["state"]
            if mode!="regular" and (cue:=briefing(g,i)):
                assert r["reply"] in cue[1]
                if mode in ("coached","coached_high") and cue[2]=="opening":
                    counts["coached_decisions"]+=1
            if i+100>=len(rows) or source(rows,i) is None:
                continue
            f=race(s)
            if probability(f,config)<.5:
                continue
            counts.update(cases=1,meet=r["reply"]==f["meet"],
                          cover=f["meet"]!=f["cover"] and r["reply"]==f["cover"],
                          ga=rows[i+100]["state"]["score"][1]-s["score"][1])
            for v in rows[i+1:i+51]:
                z=v["state"]
                if z["score"]!=s["score"] or z["mode"]!="normal":
                    counts["stoppage"]+=1
                    break
                if z["possession"][0]!=-1:
                    counts["our_touch" if z["possession"][0]==0 else "opponent_touch"]+=1
                    break
    return dict(**score_totals(scores),races=counts)


if __name__=="__main__":
    report=json.loads((OUT/"forecast.json").read_text())
    assert report["usable"]
    stages=dict(development=list(range(13587,13611)),confirmation=list(range(13611,13651)))
    save(OUT/"match-design.json",dict(seeds=stages,system=SYSTEM,method="Play full medium matches on "
         "identical seeds. Expose the movement choices only after our own low pass, a switch to a new "
         "receiver and a forecast of at least 50% interception. Compare goals, clean wins, and the "
         "next team to the ball. Require no fewer wins or clean wins, no more goals conceded, at "
         "least 90% of original goals scored, and more clean wins or fewer goals conceded. Repeat "
         "on forty different matches before qualifying on twenty fresh medium seeds."))
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs={m:pool.submit(play,stage,m,seeds,report["config"]) for m in ("regular","read")}
            result={m:j.result() for m,j in jobs.items()}
        a,b=result["read"],result["regular"]
        v=a["races"]
        passed=(v["meet"]+v["cover"]>0 and a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"]
                and a["goals_against"]<=b["goals_against"] and a["goals_for"]>=.9*b["goals_for"]
                and (a["goals_against"]<b["goals_against"] or a["clean_wins"]>b["clean_wins"]))
        save(OUT/(stage+".json"),dict(results=result,passed=passed))
        print(stage,result,passed,flush=True)
        if not passed:
            save(OUT/"decision.json",dict(stopped=stage))
            break
    else:
        folder,result=qualification(OUT/"confirmation/read","medium")
        audit(folder,BASE,"paired-original-receiver")
        save(OUT/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
        if result["passed"] and twenty_clean_wins(result["scores"]):
            qualification(folder,"hard")
