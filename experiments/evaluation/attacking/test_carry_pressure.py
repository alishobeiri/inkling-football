"""Test escaping pressure with an immediate short pass or a one-touch change of aim."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from test_restart_flight import SOURCE, SCENARIO, fixtures, config as base_config, qualification, twenty_clean_wins
from carry_pressure import GUIDE, briefing, pressure
from match_analysis import score_totals
from match_store import save
from passing_reward import passing_stats
from player_context import system_prompt
from sampling_protocol import MENU_SUFFIX

OUT = SOURCE.parents[2] / "pass-before-tackle"
SYSTEM = system_prompt(12,SCENARIO,1,GUIDE) + MENU_SUFFIX


def measure(stage,mode,seeds):
    fs = base_config("usual")
    if mode != "usual":
        fs["carry_pressure"] = dict(mode=mode,system=SYSTEM)
    passes, situations = Counter(), Counter()
    scores = []
    for g in fixtures(OUT/stage/mode, fs, seeds):
        scores.append(g["score"])
        passes.update(passing_stats(g))
        rows = g["decisions"]
        last = -20
        for t,row in enumerate(rows):
            s = row["state"]
            if pressure(s) is not None:
                if t-last>10:
                    situations["pressure_episodes"] += 1
                    # Follow until a teammate or an opponent controls the ball, or play stops.
                    for r in rows[t+1:t+16]:
                        st = r["state"]
                        if st["mode"]!="normal" or st["score"]!=s["score"]:
                            break
                        side,who = st["possession"]
                        if side==1 or side==0 and who!=s["active"]:
                            situations["opponent_first" if side==1 else "teammate_first"] += 1
                            break
                last = t
            if mode != "usual" and (cue := briefing(g,t)):
                assert row["reply"] in cue[1]
                situations["menu"] += 1
                situations["passed"] += row["reply"]=="p"
                situations["followup_pass"] += cue[0].startswith("You aimed") and row["reply"]=="p"
    return dict(**score_totals(scores), scores=scores, passing=passes, pressure=situations)


def improved(a,b):
    return (a["goals_against"]<=b["goals_against"] and a["clean_wins"]>=b["clean_wins"]
            and (a["goals_against"]<b["goals_against"] or a["clean_wins"]>b["clean_wins"])
            and a["wins"]>=b["wins"]-1 and a["goals_for"]>=.85*b["goals_for"])


def main():
    OUT.mkdir(exist_ok=True)
    stages = {"development": list(range(10653,10673)), "confirmation": list(range(10673,10713))}
    save(OUT/"design.json",dict(stages=stages,
         method="Use the observed velocity of our ball carrier and the approaching opponent to identify a "
         "likely challenge within six ticks in or near our half. Offer an open onside short pass, either "
         "immediately or by turning and checking the lane on the following tick. Inkling chooses every button.",
         rule="Reduce concessions or increase clean wins without worsening the other, maintain all but one win "
         "and at least 85% of goals scored. Repeat on 40 new matches before the frozen qualification."))
    modes = ("usual","immediate","outlet")
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=len(modes)) as pool:
            jobs = {m:pool.submit(measure,stage,m,seeds) for m in modes}
            results = {m:job.result() for m,job in jobs.items()}
        save(OUT/f"{stage}.json",results)
        print(stage,{m:[r[x] for x in ("wins","clean_wins","goals_for","goals_against","pressure")]
                     for m,r in results.items()},flush=True)
        eligible = [m for m in modes[1:] if results[m]["pressure"]["passed"] and improved(results[m],results["usual"])]
        if not eligible:
            save(OUT/"decision.json",dict(stopped=stage))
            return
        selected = max(eligible,key=lambda m:(results[m]["clean_wins"],-results[m]["goals_against"],results[m]["goals_for"]))
        modes = ("usual",selected)
    folder,r = qualification(OUT/"confirmation"/selected,"medium")
    if r["passed"] and twenty_clean_wins(r["scores"]):
        qualification(folder,"hard")


if __name__ == "__main__":
    main()
