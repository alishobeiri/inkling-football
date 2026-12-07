"""Measure genuine pace and dribble choices during established carries across the pitch."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from audit_new_qualifications import audit
from match_analysis import score_totals
from match_store import save
from possession_endings import endings,rates
from protect_carry import stage as cue
from replay_scoring_regains import LATEST
from sampling_protocol import MENU_SUFFIX
from test_restart_flight import fixtures,qualification,twenty_clean_wins
from test_whole_pitch_retention import OUT as PROJECT

OUT=PROJECT/"threatened-carries"
SYSTEM=("You control @. Keep the ball through an approaching challenge. Ease off sprint as the opponent "
        "closes. Use close dribble once sprint is off when the challenge persists. Resume normal pace after "
        "you escape. Pass or shoot when an opening develops. Choose one displayed button."+MENU_SUFFIX)
BRAKE=("You control @. Keep the ball through an approaching challenge. Ease off sprint as the opponent "
       "closes. Resume pace after you escape. Pass or shoot when an opening develops. Choose one displayed button."+MENU_SUFFIX)


def play(stage,mode,seeds,dest=OUT,source=LATEST,system=None):
    fs=json.loads((source/"features.json").read_text())
    if mode!="regular":
        fs["protect_carry"]=dict(system=system or (SYSTEM if mode=="control" else BRAKE),mode=mode)
    scores=[]
    c=Counter()
    actions=Counter()
    for g in fixtures(dest/stage/mode,fs,seeds):
        scores.append(g["score"])
        c.update(endings(g))
        rows=g["decisions"]+[dict(state=g["final_state"])]
        for i,r in enumerate(rows[:-1]):
            f=cue(rows,i,mode)
            if not f:
                continue
            k,_=f
            actions[k+"_offered"]+=1
            if r["reply"]!=k:
                continue
            actions[k+"_chosen"]+=1
            sticky=rows[i+1]["state"]["sticky"]
            if k=="d":
                actions["native_close_dribble"]+=("dribble" in sticky and "sprint" not in sticky)
            if k=="D":
                actions["native_release"]+="dribble" not in sticky
    return dict(**score_totals(scores),counts=c,per_100=rates(c),actions=actions)


def improved(a,b):
    p,q=a["counts"],b["counts"]
    n,m=p["possessions"],q["possessions"]
    return (p["giveaways"]*m<q["giveaways"]*n and (p["giveaways"]+p["stoppages"])*m<=(q["giveaways"]+q["stoppages"])*n
            and p["box_visits"]*m>=.9*q["box_visits"]*n and a["goals_for"]>=.9*b["goals_for"]
            and a["goals_against"]<=b["goals_against"] and a["clean_wins"]>=b["clean_wins"] and a["wins"]>=b["wins"])


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    stages=dict(development=list(range(14835,14855)),confirmation=list(range(14855,14895)))
    save(OUT/"design.json",dict(seeds=stages,system=SYSTEM,method="Frozen incumbent held sprint on 12,622 "
         "of 12,944 controlled carrier ticks and never held dribble in its latest 20 qualification matches. "
         "Compare no advice, releasing sprint before an established carrier runs into a tackle, and also asking "
         "for native close dribble on a later tick with sprint off. Exclude their penalty area. Measure native "
         "button states, non-shot giveaways, tempo, box visits, actual goals and clean wins. Select on 20 paired "
         "seeds and confirm on 40. A candidate must improve the rate of non-shot giveaways without raising "
         "that rate plus stoppages or worsening wins, clean wins or concessions. Require 90% of scoring and "
         "box visits. If both qualify, prefer more clean wins then fewer goals conceded then fewer giveaways."))
    modes=["regular","brake","control"]
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=len(modes)) as pool:
            jobs={m:pool.submit(play,stage,m,seeds) for m in modes}
            results={m:j.result() for m,j in jobs.items()}
        b=results["regular"]
        selected=[m for m in modes if m!="regular" and improved(results[m],b)
                  and results[m]["actions"]["R_chosen"] and (m!="control" or results[m]["actions"]["native_close_dribble"])]
        choice=min(selected,key=lambda m:(-results[m]["clean_wins"],results[m]["goals_against"],
                                          results[m]["per_100"]["giveaways"])) if selected else None
        save(OUT/(stage+".json"),dict(results=results,selected=choice))
        print(stage,results,choice,flush=True)
        if not choice:
            save(OUT/"decision.json",dict(stopped=stage))
            break
        modes=["regular",choice]
    else:
        folder,result=qualification(OUT/"confirmation"/choice,"medium")
        audit(folder,LATEST,"paired-offside-player")
        save(OUT/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
        if result["passed"] and twenty_clean_wins(result["scores"]):
            qualification(folder,"hard")
