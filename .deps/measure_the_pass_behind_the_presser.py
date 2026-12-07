"""Check how often a second-defender opening precedes a dangerous pass or a first goal."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_clean_defenses import frozen_json
from hard_evals import check, read, signature, verified_game
from mark_the_pass_while_a_teammate_closes import COOLDOWN, NAME, offer
from match_store import save
from play_defensive_context_through_full_time import study
from replay_box_entry_choices import fixtures


OUT = study(NAME)/"ordinary-pass-threats"
HORIZON = 80


def after_offer(states,t,cue):
    start = states[t]
    end = min(t+HORIZON,len(states)-1)
    first_receiver = None
    for s in states[t+1:end+1]:
        if s["score"]!=start["score"] or s["mode"]!="normal" or s["possession"][0]==0:
            break
        side,n=s["possession"]
        if side==1 and n!=cue["carrier"]:
            first_receiver=n
            break
    return dict(tick=t,end=end,full=end-t==HORIZON,named=cue["receiver"],first_receiver=first_receiver,
                near_goal=start["score"],score=states[end]["score"])


def match(path):
    game=verified_game(path.parent,int(path.stem[6:]))
    rows=game["decisions"]
    states=[r["state"] for r in rows]+[game["final_state"]]
    opens=[]
    next_offer=0
    for t,r in enumerate(rows):
        if states[t]["score"][1]:
            break
        if t>=next_offer and (cue:=offer(states[t],r["reply"])):
            opens.append(after_offer(states,t,cue))
            next_offer=t+COOLDOWN
    first=next((t for t,s in enumerate(states) if s["score"][1]),None)
    return dict(seed=game["seed"],source=signature(path),first_goal=first,openings=opens)


def main():
    OUT.mkdir(exist_ok=True)
    groups=fixtures()
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),policy=signature(Path(offer.__code__.co_filename)),
        fixtures={k:[str(p) for p in groups[k]] for k in ("public","archived")},
        method="Scan the retained player's complete development games including safe possessions. Count each "
        "first warning of an available lane with a six-second cooldown. Observe whether the next different "
        "opponent in the same attack is the named target. Count first concessions covered by at least one "
        "eight-second window once per fixture. Report censored windows separately."))
    results={}
    with ProcessPoolExecutor(2) as pool:
        for group in ("public","archived"):
            games=list(pool.map(match,groups[group]))
            events=[e for g in games for e in g["openings"] if e["full"]]
            goals=[g for g in games if g["first_goal"] is not None]
            covered=sum(any(e["tick"]<g["first_goal"]<=e["end"] for e in g["openings"]) for g in goals)
            counts=Counter(e["named"] for e in events)
            results[group]=dict(matches=len(games),eligible=len(events),censored=sum(not e["full"] for g in games for e in g["openings"]),
                first_goals=len(goals),covered_first_goals=covered,named_shirts=counts,
                next_opponent_received=sum(e["first_receiver"] is not None for e in events),
                named_opponent_received=sum(e["named"]==e["first_receiver"] for e in events))
            check(len({g["seed"] for g in games})==len(games),"Repeated fixture")
            save(OUT/(group+"-games.json"),games)
            save(OUT/(group+"-result.json"),results[group])
            print(group,results[group],flush=True)


if __name__=="__main__":
    main()
