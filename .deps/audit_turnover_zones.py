"""Trace each concession to the last controlled touch before the scoring possession."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from audit_defensive_choices import scoring_attacks
from match_store import load_match, save
from test_circulation import OUT


def zone(x):
    if x < -1/3:
        return "our defensive third"
    if x < 1/3:
        return "middle third"
    return "our attacking third"


def events(path):
    g = load_match(path)
    rows = g["decisions"]
    attacks, total = scoring_attacks(g)
    assert total == g["score"][1]
    observed = rows+[dict(state=g["final_state"])]
    covered = {a["goal_tick"] for a in attacks}
    for i in range(1,len(observed)):
        if i in covered or observed[i]["state"]["score"][1] == observed[i-1]["state"]["score"][1]:
            continue
        j=i-1
        while j>=0 and observed[j]["state"]["mode"]=="normal" and observed[j]["state"]["possession"][0]==-1:
            j-=1
        last=observed[j]["state"] if j>=0 else None
        if last and last["mode"]=="normal" and last["possession"][0]==0 and any(
                r["state"]["ball"][0] <= -1 for r in observed[j:i+1]):
            yield dict(seed=g["seed"],goal_tick=i,turnover=False,origin="our touch before the ball crossed our line",
                       our_shirt=last["possession"][1],our_last_tick=j,our_last_x_m=round(last["ball"][0]*54.4,2),
                       score_before=last["score"])
        else:
            yield dict(seed=g["seed"],goal_tick=i,turnover=False,origin="unresolved scoring sequence")
    for a in attacks:
        t = a["tick"]
        s = rows[t]["state"]
        j = t-1
        while j >= 0:
            prev = rows[j]["state"]
            if prev["mode"]!="normal" or prev["score"]!=s["score"] or prev["possession"][0]!=-1:
                break
            j-=1
        prev = rows[j]["state"] if j>=0 else None
        turnover = (prev is not None and prev["score"]==s["score"] and prev["mode"]=="normal"
                    and prev["possession"][0]==0)
        item = dict(seed=g["seed"],goal_tick=a["goal_tick"],start_tick=t,score_before=s["score"],
                    opponent_x_m=round(s["ball"][0]*54.4,2),seconds_to_goal=(a["goal_tick"]-t)/10,
                    previous_mode=prev["mode"] if prev else None,opponent_sequence=a["receivers"])
        if not turnover:
            yield dict(item, origin=a["origin"],turnover=False)
            continue
        n = prev["possession"][1]
        first=j
        while first and rows[first-1]["state"]["possession"]==[0,n] and rows[first-1]["state"]["mode"]=="normal" and rows[first-1]["state"]["score"]==s["score"]:
            first-=1
        inputs=[r["action"] for r in rows[first:j+1] if r["state"]["active"]==n]
        x=prev["ball"][0]
        yield dict(item,turnover=True,origin=zone(x),our_half=x<0,our_shirt=n,our_last_tick=j,
                   our_last_x_m=round(x*54.4,2),opponent_first_zone=zone(s["ball"][0]),opponent_first_our_half=s["ball"][0]<0,
                   controlled_ticks=j-first+1,carrier_kick_inputs=[k for k in inputs if k in ("long_pass","short_pass","high_pass","shot")])


def summarize(folder):
    files = sorted(folder.glob("match-*.json"))
    cases=[r for f in files for r in events(f)]
    lost=[r for r in cases if r["turnover"]]
    assert len({(r["seed"],r["goal_tick"]) for r in cases}) == len(cases)
    return dict(source=str(folder),matches=len(files),conceded=len(cases),open_play_turnovers=len(lost),
                by_origin=Counter(r["origin"] for r in cases),own_half_at_last_touch=sum(r["our_half"] for r in lost),
                own_half_at_opponent_control=sum(r["opponent_first_our_half"] for r in lost),
                own_third_at_opponent_control=sum(r["opponent_first_zone"]=="our defensive third" for r in lost),goals=cases)


if __name__=="__main__":
    latest=Path(json.loads((OUT/"decision.json").read_text())["qualification"])
    folders={"fresh20":latest,"preceding40":OUT/"confirmation/draw"}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={stage:pool.submit(summarize,p) for stage,p in folders.items()}
        result={stage:j.result() for stage,j in jobs.items()}
    assert not ({e["seed"] for e in result["fresh20"]["goals"]} & {e["seed"] for e in result["preceding40"]["goals"]})
    save(OUT/"conceded-by-turnover-zone.json",result)
    for stage,v in result.items():
        print(stage,{k:x for k,x in v.items() if k not in ("goals","source")},flush=True)
