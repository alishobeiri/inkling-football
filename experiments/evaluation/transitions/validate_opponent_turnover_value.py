"""Estimate the cost to Inkling when a specific opponent wins possession at a location."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json

from compare_clean_defenses import frozen_json
from map_value_after_receiving import games
from match_store import load_match, save
from player_pass_value import family
from shot_preparation import metres
from validate_player_location_values import OUT as RECEPTIONS, held_out, predict, summarize


OUT = RECEPTIONS / "opponent-control"


def turnovers(path):
    game = load_match(path)
    states = [r["state"] for r in game["decisions"]] + [game["final_state"]]
    last_team = None
    last_control = -41
    events = []
    for t,s in enumerate(states[:-300]):
        if s["mode"] != "normal" or (t and s["score"] != states[t-1]["score"]):
            last_team = None
            continue
        team,n = s["possession"]
        if team < 0:
            continue
        if team == 1 and last_team == 0 and t-last_control <= 40:
            x,y = metres(s["theirs"][n])
            gf,ga = [states[t+300]["score"][j]-s["score"][j] for j in (0,1)]
            events.append(dict(seed=game["seed"],tick=t,shirt=n,family=family(s["theirs_roles"][n]),
                               x=x,y=y,scored=gf,conceded=ga))
        last_team,last_control = team,t
    return events


def main():
    train_paths, test_paths = games(), held_out()
    assert len({p.stem for p in [*train_paths,*test_paths]}) == len(train_paths)+len(test_paths)
    OUT.mkdir(exist_ok=True, parents=True)
    frozen_json(OUT/"design.json",dict(training=[p.stem for p in train_paths],test=[p.stem for p in test_paths],
        method="Use all open-play turnovers from Inkling to the opponent with at most four seconds of loose ball, "
        "at least 30 seconds before the whistle. Predict Inkling goals for and against over the next 30 simulator "
        "seconds from the opponent's first control. Compare global, location, location with role, and location with "
        "role and player using the same fixed 12-metre Gaussian smoother, 20-reception parent weight and whole-match "
        "bootstrap as the teammate-reception study. Count the actual opponent who gained control. These values "
        "are conditional on a turnover. An attempted pass would also require forecasting the turnover and its location."))
    with ProcessPoolExecutor(max_workers=2) as pool:
        train = [r for event in pool.map(turnovers,train_paths) for r in event]
        test = [r for event in pool.map(turnovers,test_paths) for r in event]
    scores = summarize(test, predict(train,test), [int(p.stem.split("-")[1]) for p in test_paths])
    zones = defaultdict(list)
    for r in test:
        name = "defensive third" if r["x"] < -18.1 else "attacking third" if r["x"] > 18.1 else "middle third"
        zones[name].append(r)
    data = {k:dict(turnovers=len(rs),matches=len({r["seed"] for r in rs}),
                   scored=sum(r["scored"] for r in rs),conceded=sum(r["conceded"] for r in rs))
            for k,rs in zones.items()}
    report = dict(train_turnovers=len(train),test_turnovers=len(test),test_matches=len(test_paths),
                  held_out_by_turnover_position=data,scores=scores)
    save(OUT/"result.json",report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
