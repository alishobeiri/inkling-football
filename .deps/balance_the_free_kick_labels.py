"""Test the same two free kicks with one-token labels counterbalanced across both meanings and positions."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep

from choose_the_ground_restart import GUIDE,opening
from compare_clean_defenses import frozen_json
from hard_evals import check,read,signature
from match_store import save
from outlet_pass_intent import pair
from reassess_speed_after_braking import reconsider as speed
from replay_the_ground_restart import OUT as NATIVE
from sampling_protocol import BALANCED_SUFFIX
from test_counterattack_outlet_context import cached_player
from trace_the_sprint_players_matches import OUT as TRACES


OUT=NATIVE/"balanced-labels"
SYSTEM=GUIDE.removesuffix(BALANCED_SUFFIX)+(
    " The two plans have numbered labels. Read the description attached to each number on this play. "
    "Choose its number."+BALANCED_SUFFIX)


def decisions(menu,choose):
    intro,labels=menu.split("h=",1)
    loft,ground=labels.split(" | p=")
    picks=[]
    for a,b in (("1","2"),("2","1")):
        choice=choose(pair(SYSTEM,f"{intro}{a}={loft} | {b}={ground}"))
        picks.append({a:"h",b:"p"}[choice])
    return picks


def reconsider(game,t,usual,choose):
    key=speed(game,t,usual,choose)
    e=opening(game["decisions"],t,key)
    if not e:
        return key
    picks=decisions(e["menu"],choose)
    final=picks[0] if picks[0]==picks[1] else key
    game.setdefault("numbered_kick_choices",[]).append(dict(tick=t,original=key,key=final,answers=picks))
    return final


def grade(group,paths):
    while not (NATIVE/(group+"-result.json")).exists():
        sleep(5)
    raw=read(NATIVE/(group+"-choices.json"))
    buttons={(r["seed"],r["tick"]):r["key"] for r in raw}
    games=[read(NATIVE/group/p.name) for p in paths]
    events=[dict(seed=g["seed"],**e) for g in games for e in g["events"]]
    cache=cached_player(paths[0].parent)
    def choose(prompt):
        return cache.choose(prompt[1]["content"],prompt[0]["content"])
    try:
        with ThreadPoolExecutor(3) as pool:
            picks=list(pool.map(lambda e:decisions(e["menu"],choose),events))
    finally:
        cache.db.close()
        for c in cache.specialists.values():
            c.db.close()
    arms={k:Counter() for k in ("usual","buttons","numbers")}
    agreement=0
    changed=set()
    answers=[]
    for e,(a,b) in zip(events,picks,strict=True):
        agreement+=a==b
        key=a if a==b else "h"
        if key=="p":
            changed.add(e["seed"])
        answers.append(dict(seed=e["seed"],tick=e["tick"],key=key,answers=[a,b]))
        for name,k in (("usual","h"),("buttons",buttons.pop((e["seed"],e["tick"]))),("numbers",key)):
            r=e["arms"]["ground" if k=="p" else "usual"]
            arms[name].update({f:r[f] for f in ("scored","conceded","secured","lost_before_secured")})
            arms[name].update(ground_requests=int(k=="p"),actual_ground=int(r["kick"]==4),kicks=int(r["kick"] is not None))
    check(not buttons,"Different evaluated free kicks")
    a,b=arms["usual"],arms["numbers"]
    passed=(len(changed)>=3 and b["kicks"]>=a["kicks"] and b["lost_before_secured"]<a["lost_before_secured"]
            and b["secured"]>=a["secured"] and b["scored"]>=a["scored"] and b["conceded"]<=a["conceded"])
    r=dict(positions=len(events),matches=len(games),consistent_under_relabeling=agreement,changed_matches=len(changed),
           arms=arms,passed=passed)
    save(OUT/(group+"-choices.json"),answers)
    save(OUT/(group+"-result.json"),r)
    print(group,r,flush=True)
    return passed


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),native=signature(NATIVE/"design.json"),
        method="Use identical positions, visible football facts, action descriptions and native outcomes. "
        "Assign the two actions to 1/2, then 2/1. Within each mapping balance presentation order through the "
        "same hosted single-token decoder. Change the usual input only if both assignments agree. Check "
        "agreement, actual kicks, possession and goals on both groups before any full-match trial."))
    passed=True
    for group,paths in read(TRACES/"design.json")["fixtures"].items():
        passed=grade(group,[Path(p) for p in paths]) and passed
    if passed:
        from compare_box_cover_on_the_sprint_player import compare
        from play_defensive_context_through_full_time import main as play,study
        for group,suffix in (("public",""),("archived","-archive")):
            key="numbered-free-kicks"+suffix
            play(key)
            if not compare(group,"reassess-duel-speed"+suffix,key,"numbered_kick_choices") or not read(study(key)/"scorecard.json")["passed"]:
                break


if __name__=="__main__":
    main()
