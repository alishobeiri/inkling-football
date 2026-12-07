"""Ask whether to take over a defender given the expected first touch under the usual controls."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from compare_clean_defenses import frozen_json
from estimate_whether_the_opponent_will_control_the_loose_ball import OUT as RIVAL
from forecast_our_next_touch_before_switching import OUT as OURS,values
from hard_evals import check, read, signature
from learn_interceptions_during_opponent_passes import fit
from match_store import save
from read_the_race_before_switching import NAMES, describe
from receiver_interception_risk import estimate
from replay_box_entry_choices import fixtures
from sampling_protocol import BALANCED_SUFFIX
from test_counterattack_outlet_context import cached_player
from test_who_will_reach_the_loose_ball import observations
from trace_the_sprint_players_matches import load,trace_path


OUT=RIVAL/"switch-decision"
GUIDE=("You defend the left goal. @ is the shirt you control. Read the chances of the next controlled touch "
       "under your usual play. When a ball may run dead or stay in flight, a switch can disturb a defender's "
       "cover. Your teammates keep moving and can also win the second ball after an opponent's touch. "
       "Switch if taking over the nearby defender gives you a useful challenge or prevents a dangerous run. "
       "The game selects the new shirt. Choose one numbered plan."+BALANCED_SUFFIX)


def history_at(states,t):
    score=states[t]["score"]
    age=0
    for j in range(t,-1,-1):
        s=states[j]
        if s["mode"]!="normal" or s["score"]!=score:
            break
        if s["possession"][0]>=0:
            return s["possession"][0],age
        age+=1
    return None,age


def grade(group,paths,training):
    _,rows=observations(group,paths)
    games={int(p.stem[6:]):p for p in paths}
    live_forecasts={(r["seed"],r["tick"]):r for r in read(RIVAL/(group+"-switch-forecasts.json"))}
    public_models=(read(OURS/"model.json")["model"],read(RIVAL/"model.json")["model"])
    for seed in {r["seed"] for r in rows}:
        states=load(trace_path(group,games[seed]))["states"]
        if group=="public":
            other=[r for r in training if r["seed"]!=seed]
            models=(fit(other),fit([dict(r,correct=r["outcome"]=="theirs") for r in other]))
        else:
            models=public_models
        for r in (row for row in rows if row["seed"]==seed):
            t=r["tick"]
            x=values(r["state"],*history_at(states,t))
            ours,theirs=(estimate(x,m) for m in models)
            scale=max(1.,ours+theirs)
            r["chances"]=[ours/scale,theirs/scale,1-(ours+theirs)/scale]
            if r["sample"]=="live":
                frozen=live_forecasts.pop((seed,t))
                check(all(abs(x-frozen[k])<1e-8 for x,k in zip(r["chances"],("ours","theirs","neither"))),
                      "Forecast does not reproduce the held-out live estimate")
    check(not live_forecasts,"Missing held-out switch")
    cache=cached_player(paths[0].parent)
    def choose(r):
        ours,theirs,neither=r["chances"]
        text=(describe(r["state"],r["cue"])+f'Under the usual controls our chance of taking the first touch '
              f'within 2 s is {ours:.0%}, their chance is {theirs:.0%}, and the chance of a stoppage or '
              f'no controlled touch is {neither:.0%}. ')
        votes=[]
        for stay,switch in (("1","2"),("2","1")):
            reply=cache.choose(text+f'{stay}=retain @ and play {NAMES[r["key"]].replace("_"," ")} | '
                                     f'{switch}=take control of a defender to challenge or cover',GUIDE)
            votes.append({stay:"usual",switch:"switched"}[reply])
        return dict(seed=r["seed"],tick=r["tick"],sample=r["sample"],chances=r["chances"],votes=votes,
                    selected="switched" if votes==["switched","switched"] else "usual")
    try:
        with ThreadPoolExecutor(3) as pool:
            choices=list(pool.map(choose,rows))
    finally:
        cache.db.close()
        for s in cache.specialists.values():
            s.db.close()
    results={}
    for label in ("live","recorded follow-up"):
        arms={k:Counter() for k in ("usual","switched","selected")}
        for row,e in zip(rows,choices,strict=True):
            if e["sample"]!=label:
                continue
            for k,c in arms.items():
                use=e["selected"] if k=="selected" else k
                v=row[use]
                c.update(cases=1,switched=use=="switched",regains=v["regain"] is not None,
                         goals_for=v["scored"],goals_against=v["conceded"])
        results[label]=arms
    a,b=(results["live"][k] for k in ("usual","selected"))
    c,d=(results["recorded follow-up"][k] for k in ("usual","selected"))
    passed=(b["switched"]>=3 and b["regains"]>=a["regains"] and b["goals_against"]<=a["goals_against"]
            and b["goals_for"]>=a["goals_for"] and (b["regains"]>a["regains"] or b["goals_against"]<a["goals_against"])
            and d["goals_against"]<=c["goals_against"] and d["regains"]>=c["regains"])
    save(OUT/(group+"-result.json"),dict(arms=results,passed=passed,decisions=choices))
    print(group,results,passed,flush=True)


def main():
    check(all(read(p/"results.json")["passed"] for p in (RIVAL,OURS)),"Next-touch calibration failed")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),ours=signature(OURS/"model.json"),
        rival=signature(RIVAL/"model.json"),method="Use the race prompt at the same fourth-observation openings with "
        "the original action and switch as alternatives. Add the forecast for who gets the first controlled touch, "
        "including neither team. Exclude all flights from the public match being graded. Apply both frozen public "
        "models to the archive. Repeat with the two numbered labels exchanged and use the usual control on a split. "
        "Require the same live and recorded follow-up gates as the race-only prompt before a full-game test."))
    paths=fixtures()
    train=[e for p in paths["public"] for e in read(OURS/"public"/p.name)["ordinary"]]
    for group in ("public","archived"):
        grade(group,paths[group],train)


if __name__=="__main__":
    main()
