"""Play the simultaneous runner-versus-carrier choice with a coach frozen before new matches."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess

from audit_new_qualifications import audit
from branch_guard_receiver import CACHE,PARENT,ROOT
from mark_or_press import briefing
from match_analysis import score_totals
from match_store import save
from test_defensive_intent import OUT as EXPERIMENT,better
from test_restart_flight import fixtures,qualification,twenty_clean_wins

OUT=EXPERIMENT/"simultaneous-choices"


def evaluate(stage,mode,seeds,system):
    fs=json.loads((PARENT/"features.json").read_text())
    if mode!="original":
        fs["mark_or_press"]=dict(system=system)
    folder=OUT/stage/mode
    scores,counts=[],Counter()
    for g in fixtures(folder,fs,seeds):
        scores.append(g["score"])
        if mode=="original":
            continue
        rows=g["decisions"]
        for i,row in enumerate(rows[:-1]):
            cue=briefing(g,i)
            if not cue:
                continue
            key=row["reply"]
            assert key in cue[1]
            f=cue[2]
            if not isinstance(f,dict):
                continue
            if key=="c":
                category="press"
                nxt=rows[i+1]["state"]
                if nxt["score"]==row["state"]["score"] and nxt["mode"]=="normal":
                    assert "pressure" in nxt["sticky"]
            elif key==f["mark"]==f["shape"]:
                category="track_and_screen"
            else:
                category="track" if key==f["mark"] else "screen"
            counts[category]+=1
            if category in ("track","track_and_screen") and i:
                prev=briefing(g,i-1)
                if (prev and isinstance(prev[2],dict) and prev[2]["runner"]==f["runner"]
                        and rows[i-1]["reply"]==prev[2]["mark"] and rows[i-1]["state"]["active"]==row["state"]["active"]):
                    counts["continued_with_runner"]+=1
    return dict(**score_totals(scores),scores=scores,choices=counts)


if __name__=="__main__":
    systems=json.loads((OUT/"probe-design.json").read_text())["systems"]
    stages=dict(development=list(range(13113,13123)),confirmation=list(range(13123,13163)))
    save(OUT/"match-design.json",dict(stages=stages,coach="astra",
         method="Freeze Astra's existing instruction: it used both the carrier press and the tracking movement "
                "on identical archived choices. Compare with the incumbent on ten new medium games and, only "
                "on improvement, forty more. Require both choices, no worse wins or goal totals, and improved "
                "clean wins or fewer concessions. Preserve the native medium qualification gate."))
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs={m:pool.submit(evaluate,stage,m,seeds,systems["astra"]) for m in ("original","astra")}
            result={m:j.result() for m,j in jobs.items()}
        save(OUT/(stage+".json"),result)
        v=result["astra"]
        passed=better(v,result["original"]) and v["choices"].get("press",0) and v["choices"].get("track",0)
        print(stage,{m:[r[k] for k in ("wins","clean_wins","goals_for","goals_against","choices")] for m,r in result.items()},bool(passed),flush=True)
        if not passed:
            save(OUT/"match-decision.json",dict(stopped=stage))
            break
        if stage=="confirmation":
            chosen=OUT/stage/"astra"
            subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",str(chosen/f"match-{seeds[0]}.json"),
                            "--cache",str(CACHE)],cwd=ROOT,check=True)
            folder,r=qualification(chosen,"medium")
            audit(folder,PARENT,"paired-switch-only")
            save(OUT/"match-decision.json",dict(qualification=str(folder)))
            if r["passed"] and twenty_clean_wins(r["scores"]):
                qualification(folder,"hard")
