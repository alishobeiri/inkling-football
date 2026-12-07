"""Check whether a projected open short-pass lane predicts the next physical touch and progression."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import sleep

from check_receiver_forecasts_during_the_kick import OUT as FORECASTS
from compare_clean_defenses import frozen_json
from grade_keeper_outlets_before_contact import OUT as CONTACTS
from hard_evals import check, read, signature, verified_game
from match_store import save
from pass_release_routes import for_receiver
from replay_box_entry_choices import fixtures
from shot_preparation import metres


OUT=FORECASTS/"outlet-safety"


def outcome(states,request):
    t=request["tick"]
    kick=request["kick"]
    passer=request["passer"]
    opening=states[t]
    touch=request["first_touch"]
    if touch is None:
        first="no_touch"
    elif touch["team"]==1:
        first="opponent"
    elif touch["shirt"]==passer:
        first="passer"
    else:
        first="teammate"
    advanced=False
    for s in states[kick["tick"]+1:t+51]:
        if s["mode"]!="normal" or s["score"]!=opening["score"] or s["possession"][0]==1:
            break
        if s["possession"][0]==0 and s["possession"][1]!=passer and metres(s["ball"])[0]>=metres(opening["ball"])[0]+10:
            advanced=True
            break
    goals=None
    if t+100<len(states):
        goals=[0,0]
        for s in states[t+1:t+101]:
            if s["score"]!=opening["score"]:
                goals=[after-before for after,before in zip(s["score"],opening["score"])]
                break
    return dict(first=first,advanced=advanced,first_goal_10s=goals)


def inspect(job):
    group,path,forecasts=job
    physical=read(CONTACTS/group/path.name)
    check(physical["source"]==signature(path),"Physical labels came from another match")
    game=verified_game(path.parent,physical["seed"])
    states=[r["state"] for r in game["decisions"]]+[game["final_state"]]
    contacts={e["tick"]:e for e in physical["events"]}
    results=[]
    for f in forecasts:
        t=f["tick"]
        e=contacts[t]
        check(e["kick"]["target"]==f["label"] and e["kick"]["tick"]==f["contact"],"Physical pass labels disagree")
        estimates={}
        for offset in (0,2):
            shirts=f["guesses"].get(str(offset),{}).get("geometry")
            if not shirts:
                break
            r=for_receiver(states[t+offset],shirts[0],"p")
            check(r is not None,"Forecast route disappeared")
            estimates[str(offset)]=dict(shirt=shirts[0],lane=r["lane"],room=r["room"],offside=r["offside"],
                open=r["lane"]>=1.5 and r["room"]>=2 and not r["offside"])
        if len(estimates)==2:
            results.append(dict(seed=game["seed"],tick=t,estimates=estimates,**outcome(states,e)))
    return results


def counts(events):
    out={}
    for e in events:
        for offset,r in e["estimates"].items():
            key="open" if r["open"] else "crowded_or_offside"
            c=out.setdefault(offset,{}).setdefault(key,Counter())
            c["kicks"]+=1
            c["first_"+e["first"]]+=1
            c["advanced"]+=int(e["advanced"])
            if e["first_goal_10s"] is not None:
                gf,ga=e["first_goal_10s"]
                c.update(complete_goal_windows=1,scored_first=gf,conceded_first=ga)
    return out


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),source=signature(FORECASTS/"design.json"),
        method="Grade both forecast times on the same executed near-goal short passes. Apply the existing outlet "
               "clearance criteria: onside, at least 1.5 m clearance along the lane and 2 m at the projected receiver. "
               "Record the next physical touch before play stops in the request's five-second window, teammate control "
               "at least 10 m upfield before the first loss, and which side scores first within 10 seconds of request. "
               "The observed goals describe the subsequent play; no alternative passing decision is simulated here."))
    groups=fixtures()
    result={}
    with ProcessPoolExecutor(2) as pool:
        for group in ("public","archived"):
            source=FORECASTS/(group+"-forecasts.json")
            while not source.exists():
                sleep(15)
            samples=read(source)
            jobs=[(group,p,[e for e in samples if e["seed"]==int(p.stem[6:])]) for p in groups[group]]
            events=[e for game in pool.map(inspect,[j for j in jobs if j[2]]) for e in game]
            result[group]=dict(matches=len(jobs),paired_kicks=len(events),first_touches=counts(events))
            save(OUT/(group+"-events.json"),events)
            save(OUT/"results.json",result)
            print(group,result[group],flush=True)


if __name__=="__main__":
    main()
