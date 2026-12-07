"""Cross-check sprint advice between two disjoint sets of native five-second duels."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import dist,hypot
from pathlib import Path

from brake_before_the_shot import SYSTEM,offer
from compare_clean_defenses import frozen_json
from hard_evals import check,read,signature,verified_game
from match_store import save
from passing_targets import held_key
from sampling_protocol import BALANCED_SUFFIX
from score_sprint_choices_by_heading import DUELS, TURNS, OUT as RANKS
from short_pass_projection import UNIT,projected
from shot_preparation import M,metres
from show_paired_outcomes_for_receivers import neighbors
from test_counterattack_outlet_context import cached_player


OUT = TURNS/"matched-sprint-returns"
GUIDE = SYSTEM.removesuffix(BALANCED_SUFFIX)+" Compare the five-second results in similar duels from earlier matches. "+BALANCED_SUFFIX


def geometry(s,key):
    ball=metres(s["ball"])
    n=s["active"]
    side,who=s["possession"]
    if side<0:
        who=min((dist(metres(p),ball),i) for i,p in enumerate(s["theirs"]) if i and s["theirs_active"][i])[1]
    runner=metres(s["theirs"][who])
    me=metres(s["ours"][n])
    later=projected(s,"theirs",who,4)
    held=UNIT[held_key(s)]
    intended=UNIT[key]
    shot_gap=max(.01,dist(later,(-M,0)))
    shadow=tuple(x+(y-x)*min(2.5,shot_gap)/shot_gap for x,y in zip(later,(-M,0)))
    def closing(direction):
        return dist(me,shadow)-dist(tuple(x+y for x,y in zip(me,direction)),shadow)
    return [M+runner[0],abs(runner[1]),me[0]-runner[0],dist(me,ball),float(side<0),
            dist(projected(s,"ours",n,4),later)-dist(me,runner),hypot(*metres(s["ours_direction"][n])),
            sum(a*b for a,b in zip(held,intended)),closing(held),closing(intended)]


def dataset(study,name):
    paths = list(map(Path,read(study/"design.json")["fixtures"]))
    rows=[]
    for path in paths:
        game=verified_game(path.parent,int(path.stem[6:]))
        labelled=read(RANKS/name/path.name)
        check(labelled["trace"]==signature(path),"Different source sprint fixture")
        for r in labelled["rows"]:
            t=r["tick"]
            s=game["decisions"][t]["state"]
            key=game["decisions"][t]["reply"]
            text=offer(s,key)
            check(bool(text),"Different sprint menu")
            rows.append(dict(seed=game["seed"],tick=t,key=key,original=r["picks"]["existing"],x=geometry(s,key),
                             text=text,arms=r["arms"]))
    return rows,paths[0].parent


def score(rows,bank,profile):
    cache=cached_player(profile)
    def choose(r):
        sample=neighbors(r["x"],bank)[:8]
        check(len(sample)==8,"Eight different reference matches are required")
        stats={arm:(sum(v[arm]["conceded"] for v in sample),sum(v[arm]["regain"] is not None for v in sample))
               for arm in ("usual","brake")}
        a,b=(stats[k] for k in ("usual","brake"))
        extra=(f'Eight nearby situations from eight other matches. Steering with sprint held conceded {a[0]} goals '
               f'and recovered the ball {a[1]} times within five seconds. Releasing sprint conceded {b[0]} goals '
               f'and recovered the ball {b[1]} times. ')
        key=cache.choose(extra+r["text"],GUIDE)
        check(key in (r["key"],"R"),"Unlisted sprint choice")
        return dict(seed=r["seed"],tick=r["tick"],reference=stats,choice=key)
    try:
        with ThreadPoolExecutor(3) as pool:
            choices=list(pool.map(choose,rows))
    finally:
        cache.db.close()
        for specialist in cache.specialists.values():
            specialist.db.close()
    total={}
    for name,keys in (("usual",[r["key"] for r in rows]),("speed_prompt",[r["original"] for r in rows]),
                      ("matched_prompt",[p["choice"] for p in choices])):
        c=Counter()
        for r,k in zip(rows,keys,strict=True):
            v=r["arms"]["brake" if k=="R" else "usual"]
            c.update(duels=1,releases=int(k=="R"),conceded=int(v["conceded"]),regains=int(v["regain"] is not None))
        total[name]=c
    return choices,total


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(evaluator=signature(Path(__file__)),sources=signature(RANKS/"design.json"),
                method="Use only pre-input pitch geometry. Evaluate 216 lead-protection player opportunities using the "
                       "separate incumbent turns as the reference, then reverse the comparison. Each of the eight nearest "
                       "reference matches casts one vote. Grade all replayed positions including successful original plays. "
                       "These previously inspected cohorts are development tests."))
    sets={name:dataset(s,name) for name,s in (("public",DUELS),("separate_turns",TURNS))}
    a,b=(set(r["seed"] for r in rows) for rows,_ in sets.values())
    check(a.isdisjoint(b),"Reference matches overlap evaluated fixtures")
    report={}
    for name,other in (("separate_turns","public"),("public","separate_turns")):
        rows,profile=sets[name]
        choices,report[name]=score(rows,sets[other][0],profile)
        save(OUT/(name+"-choices.json"),choices)
        save(OUT/"results.json",report)
        print(name,report[name],flush=True)


if __name__=="__main__":
    main()
