"""Give the actual receiver an outlet after a completed circulation pass in full medium games."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from audit_new_qualifications import audit
from branch_runner_or_carrier import SCENARIO
from defensive_switch import SWITCH_RULES
from match_analysis import score_totals
from match_store import save
from player_context import system_prompt
from possession_pass import followup,retain
from sampling_protocol import MENU_SUFFIX
from test_circulation import OUT as CIRCULATION, receipt
from test_restart_flight import fixtures,qualification,twenty_clean_wins

OUT=CIRCULATION/"risky-regains/possession-pass/hosted-receiver"
SYSTEM=system_prompt(12,SCENARIO,1,
    "We lead and want to keep the ball. You just received a teammate's pass. Check who is open and whether "
    "that player has another safe pass. A return or square pass can buy time. If your own space is better, "
    "take a touch. An outlet with room can be a good pass in any direction. Choose one displayed button.")+"\n"+SWITCH_RULES+MENU_SUFFIX


def measure(stage,mode,seeds):
    fs=json.loads((CIRCULATION/"confirmation/draw/features.json").read_text())
    if mode=="receiver":
        fs["possession_followup"]=dict(system=SYSTEM)
    scores,c=[],Counter()
    for g in fixtures(OUT/stage/mode,fs,seeds):
        scores.append(g["score"])
        observed=dict(g,features=dict(g["features"],possession_followup=dict(system=SYSTEM)))
        rows=g["decisions"]
        for i,r in enumerate(rows[:-50]):
            cue=followup(observed,i)
            if not cue or cue[2]["phase"]!="receive":
                continue
            p=cue[2]
            c.update(cases=1,**retain(rows[i:i+151]))
            if mode=="receiver":
                assert r["reply"] in cue[1]
            if r["reply"]=="p":
                c.update(p=1,square=abs(p["dx"])<=3,backward=p["dx"] < -3)
                receipt(rows,i,c,p["target"])
    return dict(**score_totals(scores),moves=c)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    stages=dict(development=list(range(13475,13491)),confirmation=list(range(13491,13531)))
    save(OUT/"design.json",dict(stages=stages,system=SYSTEM,method=(
        "Keep the existing draw-and-pass prompt exactly as it was until a teammate actually receives the "
        "ball. Where a new safe outlet has a further option, tell the actual receiver about the return, "
        "square or forward pass and offer its direction on the next tick. Compare with unchanged play "
        "on matched seeds. Measure uninterrupted possession at two and five seconds after these receptions "
        "and both goal totals. Continue only if five-second retention improves with at least four observed "
        "positions per arm and genuine passes, no loss of wins or clean wins, no more conceded and at least "
        "90% of goals for. The medium gate remains twenty clean wins.")))
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs={m:pool.submit(measure,stage,m,seeds) for m in ("draw","receiver")}
            result={m:j.result() for m,j in jobs.items()}
        save(OUT/(stage+".json"),result)
        print(stage,result,flush=True)
        a,b=result["receiver"],result["draw"]
        x,y=a["moves"],b["moves"]
        if not(min(x["cases"],y["cases"])>=4 and x["p"] and x["intended_receiver"] and
               x["five"]*y["cases"]>y["five"]*x["cases"] and a["goals_against"]<=b["goals_against"]
               and a["clean_wins"]>=b["clean_wins"] and a["wins"]>=b["wins"] and a["goals_for"]>=.9*b["goals_for"]):
            save(OUT/"decision.json",dict(stopped=stage))
            break
    else:
        folder,r=qualification(OUT/"confirmation/receiver","medium")
        audit(folder,CIRCULATION/"confirmation/draw","paired-original-circulation")
        save(OUT/"decision.json",dict(qualification=str(folder)))
        if r["passed"] and twenty_clean_wins(r["scores"]):
            qualification(folder,"hard")
