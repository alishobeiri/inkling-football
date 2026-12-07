"""Test the first touch after a defender running back wins a contested ball."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import subprocess

from audit_contested_regains import OUT, regains
from test_restart_flight import ROOT, CACHE, SCENARIO, config, fixtures, qualification, twenty_clean_wins
from regain_touch import GUIDE, briefing
from player_context import system_prompt
from sampling_protocol import MENU_SUFFIX
from passing_reward import passing_stats
from match_analysis import score_totals
from match_store import save
from test_carry_pressure import improved

SYSTEM=system_prompt(12,SCENARIO,1,GUIDE)+MENU_SUFFIX


def settings(mode):
    fs=config("meet")
    if mode!="original":
        fs["regain_touch"]=dict(mode=mode,system=SYSTEM)
    return fs


def measure(stage,mode,seeds):
    scores=[]
    exposure,passing=Counter(),Counter()
    for g in fixtures(OUT/stage/mode,settings(mode),seeds):
        scores.append(g["score"])
        passing.update(passing_stats(g))
        for c in regains(g):
            if c["vx"]>=-.08 or c["nearest"]>=4:
                continue
            exposure.update(regains=1,loss_3s=c["loss"] is not None,goals=c["goals_against"])
        if mode!="original":
            for t,r in enumerate(g["decisions"]):
                if cue:=briefing(g,t):
                    assert r["reply"] in cue[1]
                    exposure["choices"]+=1
                    label=cue[0].split(r["reply"]+"=")[1].split(" | ")[0]
                    exposure["took_alternative"]+=("ease off" in label or "open side" in label)
    return dict(**score_totals(scores),scores=scores,regains=exposure,passing=passing)


def main():
    OUT.mkdir(exist_ok=True)
    stages={"development":list(range(10833,10853)),"confirmation":list(range(10853,10893))}
    save(OUT/"design.json",dict(stages=stages,parent="Unchanged long-free-kick forecast",
         method="At the first controlled backward-moving recovery with an opponent under 4 m away, compare "
         "easing sprint or moving into the least crowded sideways or forward route. No subsequent action is forced.",
         advance="Improve clean wins or goals against without regressing on the other. Retain all but one win and "
         "85% of goals scored, with an alternative selected. Repeat on 40 new matches."))
    modes=("original","ease","escape")
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=len(modes)) as pool:
            jobs={k:pool.submit(measure,stage,k,seeds) for k in modes}
            result={k:j.result() for k,j in jobs.items()}
        save(OUT/f"{stage}.json",result)
        print(stage,{k:[r[n] for n in ("wins","clean_wins","goals_for","goals_against","regains")] for k,r in result.items()},flush=True)
        eligible=[k for k in modes[1:] if result[k]["regains"]["took_alternative"] and improved(result[k],result["original"])]
        if not eligible:
            save(OUT/"decision.json",dict(stopped=stage))
            return
        chosen=max(eligible,key=lambda k:(result[k]["clean_wins"],-result[k]["goals_against"],result[k]["goals_for"]))
        modes=("original",chosen)
    src=OUT/"confirmation"/chosen
    subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*[str(src/f"match-{s}.json") for s in seeds[::16]],"--cache",str(CACHE)],check=True,cwd=ROOT)
    q,r=qualification(src,"medium")
    if r["passed"] and twenty_clean_wins(r["scores"]):
        qualification(q,"hard")


if __name__=="__main__":
    main()
