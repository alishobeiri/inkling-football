"""Compare the selected first-move briefing with the incumbent on new full medium fixtures."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audit_new_qualifications import audit
from match_analysis import score_totals
from match_store import save
from sampling_protocol import MENU_SUFFIX
from test_field_value_defense import SOURCE
from test_restart_flight import fixtures,qualification,twenty_clean_wins
from test_turnover_value_pairs import OUT as FORKS
from turnover_heading import messages

OUT=FORKS/"full-matches"
STAGES=dict(development=list(range(15015,15035)), confirmation=list(range(15035,15075)))
SYSTEM=("You control @. After losing the ball at close range, read which way the ball and your body are "
        "already moving. Recover the next touch if you can reach it. Choose between the two listed directions."+MENU_SUFFIX)


def play(stage,arm):
    fs=json.loads((SOURCE/"features.json").read_text())
    mode=json.loads((FORKS/"selected.json").read_text())["rule"]
    cfg=dict(system=SYSTEM,rule=mode)
    if arm=="next_touch":
        fs["turnover_heading"]=cfg
    c=Counter()
    scores=[]
    for g in fixtures(OUT/stage/arm,fs,STAGES[stage]):
        scores.append(g["score"])
        study=dict(g,features=dict(g["features"],turnover_heading=cfg))
        for i,row in enumerate(g["decisions"]):
            cue=messages(study,i)
            if not cue:continue
            text=cue[-1]["content"]
            options=text.split(". ")[-1].split(" | ")
            toward=next(v.split("=")[0] for v in options if "toward the projected" in v)
            c["cues"]+=1
            c["next_touch_chosen"]+=row["reply"]==toward
            for a in g["decisions"][i+1:i+11]:
                st=a["state"]
                if st["mode"]!="normal" or st["score"]!=row["state"]["score"]:
                    break
                if st["possession"][0]==0:
                    c["regained_within_one_second"]+=1
                    break
    return dict(**score_totals(scores),scores=scores,choices=c)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    stage=sys.argv[1]
    if stage=="design":
        save(OUT/"design.json",dict(seeds=STAGES,source=str(SOURCE),system=SYSTEM,
             rule="A fresh pair shares the same seed and checkpoint. Change only the two-option prompt after a contested own-half touch. Show the cue when the first displayed direction is geometrically worse. Require actual use, no fewer wins or clean wins, no increase in goals conceded, 90% of goals for and an improvement in concessions or clean wins. Confirm on forty, then qualify on twenty unused medium seeds."))
    elif stage=="qualify":
        assert json.loads((OUT/"confirmation.json").read_text())["passed"]
        folder,result=qualification(OUT/"confirmation/next_touch","medium")
        audit(folder,SOURCE,"paired-incumbent")
        save(OUT/"qualification.json",dict(folder=str(folder),passed=result["passed"]))
        if result["passed"] and twenty_clean_wins(result["scores"]):
            qualification(folder,"hard")
    else:
        mode=json.loads((FORKS/"selected.json").read_text())["rule"]
        counts=json.loads((FORKS/"geometry-confirmation.json").read_text())[mode]
        assert counts["n"]>=30 and counts["other_against"]<counts["base_against"]
        assert counts["other_for"]-counts["other_against"]>=counts["base_for"]-counts["base_against"]
        if stage=="confirmation":
            assert json.loads((OUT/"development.json").read_text())["passed"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            arms=("usual","next_touch")
            result=dict(zip(arms,pool.map(lambda m:play(stage,m),arms)))
        a,b=result["next_touch"],result["usual"]
        passed=(a["choices"]["next_touch_chosen"]>0 and a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"]
                and a["goals_against"]<=b["goals_against"] and a["goals_for"]>=.9*b["goals_for"]
                and (a["clean_wins"]>b["clean_wins"] or a["goals_against"]<b["goals_against"]))
        save(OUT/(stage+".json"),dict(results=result,passed=passed))
        print(stage,result,passed,flush=True)
