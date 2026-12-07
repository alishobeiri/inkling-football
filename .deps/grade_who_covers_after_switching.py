"""Can Inkling recognize when handing its current marker back to the game protects the goal?"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import dist
from pathlib import Path
from time import sleep

from compare_clean_defenses import frozen_json
from compare_outcomes_for_box_carries import report
from hard_evals import check,read,signature,verified_game
from match_store import save
from phase_controls import keys_for
from replay_box_entry_choices import OUT as NATIVE, fixtures
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import projected
from test_counterattack_outlet_context import cached_player
from test_press_or_switch_on_carries import BASE,OUT as PREVIOUS,position


OUT = PREVIOUS/"who-covers-after-switching"
SYSTEM = (BASE+" When you change defenders, the former @ keeps playing under the game's control. A nearby "
          "marker can therefore stay with the runner after you switch away. Pressing instead commits the current "
          "@ to the carrier. If the original run already covers the danger, continue it. The game decides who "
          "gets the switch. Read where the defenders are going before choosing."+BALANCED_SUFFIX)


def observation(s,usual):
    carrier,n = s["possession"][1],s["active"]
    rival = projected(s,"theirs",carrier,4)
    current = projected(s,"ours",n,4)
    gap,other = min((dist(projected(s,"ours",i,4),rival),i) for i,on in enumerate(s["ours_active"]) if on and i and i!=n)
    labels = {usual:"continue "+keys_for(True,True)[usual].replace("_"," ")}
    labels.setdefault("c","send the current @ to press the carrier")
    labels.setdefault("w","hand the current marker back to the game and take another defender if assigned")
    return (position(s)+f' In 0.4 s at present velocities, @ projects {dist(current,rival):.1f} m from the runner '
            f'and {"goal-side of" if current[0]<rival[0] else "upfield of"} him. Closest projected alternative #{other} '
            f'is {gap:.1f} m from the runner. '+" | ".join(f"{b}={meaning}" for b,meaning in labels.items()))


def pick(item):
    path,group,cache = item
    dest = OUT/group/path.name
    recorded = PREVIOUS/group/path.name
    stamp = dict(source=signature(path),choices=signature(recorded))
    if dest.is_file():
        record = read(dest)
        check(record["hashes"]==stamp,"Original carry choices changed")
        return record
    old = read(recorded)
    g = verified_game(path.parent,old["seed"])
    check(old["trace_sha256"]==stamp["source"],"Different source match")
    rows = []
    for e in old["cases"]:
        t = e["tick"]
        s = g["decisions"][t]["state"]
        usual = g["decisions"][t]["reply"]
        check(usual==e["usual"],"Different original action")
        menu = {usual:"usual"}
        menu.setdefault("c","controlled_press")
        menu.setdefault("w","switch")
        text = observation(s,usual)
        arm = menu[cache.choose(text,SYSTEM)]
        rows.append(dict(tick=t,choice=arm,original=e["picks"]["plain"],observation=text))
    record = dict(seed=g["seed"],hashes=stamp,rows=rows)
    save(dest,record)
    return record


def main():
    paths = fixtures()
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(evaluator=signature(Path(__file__)),system=SYSTEM,native=signature(NATIVE/"design.json"),
        method="Keep the three available buttons and compare the prior rotation prompt with a read that describes "
               "what happens to the former marker and where both players will be in 0.4 s. Freeze the prompt and "
               "choose before grading on the separate fixtures. Report five-second goals against, stable regains "
               "and the safer button in mismatched press-versus-switch outcomes. Public results are development."))
    groups = {}
    for group in ("public","archived"):
        (OUT/group).mkdir(exist_ok=True)
        cache = cached_player(paths[group][0].parent)
        try:
            with ThreadPoolExecutor(3) as pool:
                groups[group] = list(pool.map(pick,[(p,group,cache) for p in paths[group]]))
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
    results={}
    for group,games in groups.items():
        while not all((NATIVE/group/p.name).exists() for p in paths[group]):
            sleep(15)
        events=[]
        decisions=[]
        for path,game in zip(paths[group],games,strict=True):
            outcomes=read(NATIVE/group/path.name)
            check(game["hashes"]["source"]==outcomes["hashes"]["match"],"Source of native alternatives changed")
            for e,d in zip(outcomes["events"],game["rows"],strict=True):
                check(e["tick"]==d["tick"],"Different decision frames")
                events.append(e)
                decisions.append(d)
        results[group]={}
        for name in ("original","choice"):
            arms=[d[name] for d in decisions]
            sensitive={}
            for e,arm in zip(events,arms,strict=True):
                a,b=(e["arms"][k]["conceded"] for k in ("switch","controlled_press"))
                if a!=b:
                    better="controlled_press" if a else "switch"
                    c=sensitive.setdefault(better,Counter())
                    c.update(cases=1,chosen=int(e["buttons"][arm]==e["buttons"][better]))
            results[group][name]=dict(**report(events,arms),choices=Counter(arms),safer=sensitive)
        save(OUT/"results.json",results)
        print(group,results[group],flush=True)


if __name__=="__main__":
    main()
