"""Test turning early only for a reachable challenge, including before an opponent's first touch."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
from test_turnover_steps import OUT,ROOT,CACHE,matches,save,qualification,twenty_clean_wins

DEST=OUT/"reachable-duels"
GROUPS={"development":list(range(10161,10181)),"confirmation":list(range(10181,10221))}


def main():
    DEST.mkdir(exist_ok=True,parents=True)
    save(DEST/"design.json",dict(groups=GROUPS,
        method="Duel only offers the turn when @ is within 5 m of the next projected touch and close to being first among our outfielders. Anticipate also recognizes a low ball from our last possession when an opponent projects within 1.35 m over the next four ticks and @ is projected 2–5 m from that interception. Both use only information available before pressing a button.",
        gate="Keep at least as many clean wins, concede no more, and improve at least one of these two measures. Allow one fewer win and retain 85% of scoring. Require every targeted decision from its menu. Confirm on 40 independent seeds before a frozen medium qualification."))
    modes=("usual","duel","anticipate")
    for stage,seeds in GROUPS.items():
        with ThreadPoolExecutor(max_workers=len(modes)) as pool:
            jobs={k:pool.submit(matches,stage,k,seeds,DEST) for k in modes}
            result={k:j.result() for k,j in jobs.items()}
        save(DEST/f"{stage}.json",result)
        print(stage,{k:[r[x] for x in ("wins","clean_wins","goals_for","goals_against","buttons")] for k,r in result.items()},flush=True)
        base=result["usual"]
        eligible=[k for k,r in result.items() if k!="usual" and not r["buttons"].get("outside_menu")
                  and r["clean_wins"]>=base["clean_wins"] and r["goals_against"]<=base["goals_against"]
                  and (r["clean_wins"]>base["clean_wins"] or r["goals_against"]<base["goals_against"])
                  and r["wins"]>=base["wins"]-1 and r["goals_for"]>=.85*base["goals_for"]]
        if not eligible:
            save(DEST/"decision.json",dict(stopped=stage));return
        best=max(eligible,key=lambda n:(result[n]["clean_wins"],-result[n]["goals_against"],result[n]["goals_for"]))
        modes=("usual",best)
    source=DEST/"confirmation"/best
    subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*[str(source/f"match-{s}.json") for s in seeds[::15]],"--cache",str(CACHE)],cwd=ROOT,check=True)
    m,r=qualification(source,"medium")
    if r["passed"] and twenty_clean_wins(r["scores"]):qualification(m,"hard")


if __name__=="__main__":
    main()
