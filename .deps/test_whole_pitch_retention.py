"""Test whether a pitch-wide possession cue reduces giveaways per 100 possessions and improves full matches."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from functools import partial
import json

from audit_new_qualifications import audit
from calibrate_defensive_pass_power import OUT as POWER,report,sample
from match_analysis import score_totals
from match_store import save
from pass_gauge import read
from possession_endings import endings,rates
from replay_scoring_regains import LATEST
from sampling_protocol import MENU_SUFFIX
from test_archived_tactics_together import OUT as LEAGUE
from test_restart_flight import fixtures,qualification,twenty_clean_wins

OUT=POWER/"whole-pitch-retention"
SYSTEM=("You control @. Keep possession by passing to a teammate with room and a clear lane. Your "
        "pass is already underway. A short release or an extra tick can select different teammates. "
        "Use one listed button."+MENU_SUFFIX)


def play(stage,mode,seeds,params):
    fs=json.loads((LATEST/"features.json").read_text())
    if mode=="retain":
        fs["pass_gauge"]=dict(params=params,system=SYSTEM,whole_pitch=True)
    c=Counter()
    action=Counter()
    scores=[]
    by_seed=[]
    for g in fixtures(OUT/stage/mode,fs,seeds):
        scores.append(g["score"])
        v=endings(g)
        c.update(v)
        by_seed.append(dict(seed=g["seed"],score=g["score"],counts=v))
        for i,r in enumerate(g["decisions"]):
            f=read(g["decisions"],i,params,True)
            if not f:
                continue
            side="own" if r["state"]["ball"][0]<0 else "opposing"
            expected="5" if f["release"]["safe"] else f["key"]
            action[side+"_cues"]+=1
            action[side+"_chose_open"]+=r["reply"]==expected
    save(OUT/stage/mode/"possession-endings.json",by_seed)
    return dict(**score_totals(scores),counts=c,per_100=rates(c),passing=action)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    params=json.loads((POWER/"results.json").read_text())["params"]
    seeds=dict(development=list(range(14775,14795)),confirmation=list(range(14795,14835)))
    save(OUT/"design.json",dict(method="Use the entire pitch. Check the previously frozen duration parameters "
         "against attacking-half releases on 40 archived fixtures first. Count each open-play spell as a "
         "possession until first opponent touch, score, stoppage or full time; a loose ball alone does not "
         "end it. Separate opponent recoveries when the last carrier's last kick was a shot request within "
         "1.2 s of losing control. Track stoppages and box visits separately. Require fewer non-shot "
         "giveaways per possession, no increase even counting stoppages as failures, no worse wins, clean "
         "wins or goals allowed and at least 90% of original goals and box-visit rate. Test 40 new fixtures "
         "before qualification. Existing shots remain available before a pass is started.",seeds=seeds,system=SYSTEM))
    archive=sorted((LEAGUE/"confirmation/offside").glob("match-*.json"))
    assert len(archive)==40
    with ProcessPoolExecutor(max_workers=3) as pool:
        cases=[r for rs in pool.map(partial(sample,opposing=True),archive) for r in rs]
    signals=report(cases,params)
    save(OUT/"attacking-half-calibration.json",signals)
    v=signals["stable"]
    print("attacking half",signals,flush=True)
    if v["attempts"]<100 or v["duration_correct"]<v["old_correct"]:
        save(OUT/"decision.json",dict(stopped="unseen attacking-half target forecast"))
    else:
        for stage,ss in seeds.items():
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs={m:pool.submit(play,stage,m,ss,params) for m in ("retain","regular")}
                a,b=jobs["retain"].result(),jobs["regular"].result()
            ca,cb=a["counts"],b["counts"]
            na,nb=ca["possessions"],cb["possessions"]
            passed=(a["passing"]["opposing_chose_open"]>0 and ca["giveaways"]*nb<cb["giveaways"]*na
                    and (ca["giveaways"]+ca["stoppages"])*nb<=(cb["giveaways"]+cb["stoppages"])*na
                    and ca["box_visits"]*nb>=.9*cb["box_visits"]*na and a["wins"]>=b["wins"]
                    and a["clean_wins"]>=b["clean_wins"] and a["goals_against"]<=b["goals_against"]
                    and a["goals_for"]>=.9*b["goals_for"])
            save(OUT/(stage+".json"),dict(retain=a,regular=b,passed=passed))
            print(stage,a,b,passed,flush=True)
            if not passed:
                save(OUT/"decision.json",dict(stopped=stage))
                break
        else:
            folder,result=qualification(OUT/"confirmation/retain","medium")
            audit(folder,LATEST,"paired-offside-player")
            save(OUT/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
            if result["passed"] and twenty_clean_wins(result["scores"]):
                qualification(folder,"hard")
