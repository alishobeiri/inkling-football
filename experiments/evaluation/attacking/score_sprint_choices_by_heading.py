"""Compare Inkling's speed decision with and without the cost of delaying a defensive turn."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import dist, hypot
from pathlib import Path
from time import sleep

from brake_before_the_shot import SYSTEM, offer
from compare_clean_defenses import frozen_json
from hard_evals import TRIALS, check, read, signature, verified_game
from match_store import save
from passing_targets import held_key
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import UNIT, projected
from shot_preparation import M, metres
from test_counterattack_outlet_context import cached_player


DUELS = TRIALS / "protect-clean-lead-v1/braking-on-the-actual-approach"
TURNS = TRIALS / "defender-trailing-ball-v1/turn-before-braking"
OUT = DUELS / "read-the-cost-of-a-turn"
GUIDE = (SYSTEM.removesuffix(BALANCED_SUFFIX) + " Only one button can be pressed this tick. "
         "Check which way @ will keep moving if you ease off now. When a turn is needed to stay in the "
         "shooting lane, you can turn immediately with sprint held. When both choices keep the same heading, "
         "judge whether @ is about to overrun the challenge." + BALANCED_SUFFIX)


def geometry(s, key):
    n = s["active"]
    hold = held_key(s)
    bx,by = metres(s["ball"])
    side,who = s["possession"]
    if side != 1:
        _,who = min((dist(metres(p),(bx,by)),i) for i,p in enumerate(s["theirs"]) if i and s["theirs_active"][i])
    runner = projected(s,"theirs",who,4)
    length = max(.01,dist((-M,0),runner))
    shoulder = tuple(a+(b-a)*min(2.5,length)/length for a,b in zip(runner,(-M,0)))
    me = metres(s["ours"][n])
    def error(k):
        return dist(tuple(a+b for a,b in zip(me,UNIT[k])), shoulder)
    if hold == key:
        text = "Both choices keep the same direction."
    else:
        text = (f'One metre on the requested turn would leave @ {error(key):.1f} m from that point. '
                f'One metre on the held direction would leave @ {error(hold):.1f} m away.')
    speed = hypot(*metres(s["ours_direction"][n])) * 10
    return (f'@ is moving at {speed:.1f} m/s. Track a point 2.5 m goal-side of the attacker’s '
            f'projected position in 0.4 s. {text} ')


def enhanced(state, key):
    text = offer(state,key)
    if text is None:
        return
    start = text.index(key+"=")
    return text[:start]+geometry(state,key)+text[start:]


def one(item):
    path, source, folder, cache = item
    dest = OUT/folder/path.name
    ref = read(source)
    trace = signature(path)
    check(ref["stamp"]["trace"] == trace if "stamp" in ref else ref["hashes"]["source"] == trace,
          "Speed outcomes refer to another match")
    if dest.exists():
        prior = read(dest)
        check(prior["trace"]==trace and prior["replay"]==signature(source), "Frozen speed forecast changed")
        return prior
    game = verified_game(path.parent, int(path.stem[6:]))
    rows = []
    for e in ref.get("events",ref.get("cases",[])):
        r = game["decisions"][e["tick"]]
        s, key = r["state"], r["reply"]
        text, plus = offer(s,key), enhanced(s,key)
        check(text is not None and plus is not None, "Event failed original sprint trigger")
        base = e["arms"]["usual"]
        slowed = e["arms"]["brake" if "brake" in e["arms"] else "brake_now"]
        picks = {}
        for name,prompt,observation in (("existing",SYSTEM,text),("turn_cost",GUIDE,plus)):
            choice = cache.choose(observation,prompt)
            check(choice in (key,"R"),"Unlisted speed action")
            picks[name] = choice
        rows.append(dict(tick=e["tick"],held=held_key(s),key=key,picks=picks,
                         arms={"usual":base,"brake":slowed}))
    record = dict(trace=trace,replay=signature(source),seed=game["seed"],rows=rows)
    save(dest,record)
    return record


def total(rows, actor):
    c = Counter()
    for row in rows:
        change = actor!="usual" and row["picks"][actor]=="R"
        base = row["arms"]["usual"]
        v = row["arms"]["brake" if change else "usual"]
        c.update(cases=1,releases=int(change),scored=int(v["scored"]),conceded=int(v["conceded"]),
                 regains=int(v["regain"] is not None),saved=int(base["conceded"] and not v["conceded"]),
                 introduced=int(v["conceded"] and not base["conceded"]))
    return c


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(evaluator=signature(Path(__file__)),guide=GUIDE,
                sources=[signature(f/"design.json") for f in (DUELS,TURNS)],
                method="Fix the original opportunity and both native outcomes. Show each prompt the same two "
                       "buttons and compare its chosen action on the 40 public games and 20 separate turning drills. "
                       "Score the release itself with all later native inputs fixed. Break down by whether a turn is displaced."))
    reports={}
    for label,root,sub in (("public",DUELS,"replays"),("separate_turns",TURNS,"matches")):
        while not (root/"results.json").exists():
            sleep(15)
        files = [Path(f) for f in read(root/"design.json")["fixtures"]]
        (OUT/label).mkdir(exist_ok=True)
        cache = cached_player(files[0].parent)
        try:
            with ThreadPoolExecutor(3) as pool:
                games=list(pool.map(one,[(p,root/sub/p.name,label,cache) for p in files]))
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        rows=[r for g in games for r in g["rows"]]
        groups={"all":rows, "same_heading":[r for r in rows if r["key"]==r["held"]],
                "turn_requested":[r for r in rows if r["key"]!=r["held"]]}
        reports[label]={group:{actor:total(cs,actor) for actor in ("usual","existing","turn_cost")}
                        for group,cs in groups.items() if cs}
        save(OUT/"results.json",reports)
        print(label,reports[label],flush=True)


if __name__=="__main__":
    main()
