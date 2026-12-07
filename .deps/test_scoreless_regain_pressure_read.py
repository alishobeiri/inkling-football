"""Rescore the same carry and pass forks with the opponent's approach and the carrier's body motion."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import dist, hypot
from pathlib import Path
from time import sleep

from compare_clean_defenses import frozen_json
from hard_evals import check, read, signature, verified_game
from match_store import save
from short_pass_projection import UNIT, projected
from shot_preparation import metres
from test_counterattack_outlet_context import cached_player
from test_scoreless_regain_first_action import OUT as BASE, SYSTEM, offer


OUT = BASE/"approach-and-body"


def context(s, key):
    text,tag = offer(s,key)
    n = s["active"]
    me = metres(s["ours"][n])
    opponents = [j for j,on in enumerate(s["theirs_active"]) if on]
    rival = min(opponents,key=lambda j:dist(me,metres(s["theirs"][j])))
    here = metres(s["theirs"][rival])
    gap = dist(here,me)
    near = min((dist(projected(s,"ours",n,t),projected(s,"theirs",rival,t)),t) for t in range(6))
    toward = sum((a-b)*u for a,b,u in zip(here,me,UNIT[key]))
    velocity = metres(s["ours_direction"][n])
    speed = 10*hypot(*velocity)
    along = 10*sum(a*u for a,u in zip(velocity,UNIT[key]))
    before,after = text.split(f"{key}=",1)
    detail = (f"The closest challenger is {toward:+.1f} m along the intended carry line "
              f"(positive means ahead), {gap:.1f} m away in total. If both players keep moving as now, "
              f"their closest separation over 0.5 s is {near[0]:.1f} m at {near[1]/10:.1f} s. "
              f"Your body speed is {speed:.1f} m/s, with {along:+.1f} m/s along the intended carry. ")
    return before+detail+f"{key}="+after,tag["options"]


def evaluate(group, paths):
    cache = cached_player(paths[0].parent)
    (OUT/group).mkdir(exist_ok=True)
    def one(path):
        source = BASE/group/path.name.replace("match-","seed-")
        # The upstream replay publishes the full paired record atomically.
        while not source.exists():
            sleep(2)
        rows = read(source)["records"]
        if not rows:
            return []
        dest = OUT/group/path.name
        if dest.is_file():
            return read(dest)
        g = verified_game(path.parent,int(path.stem[6:]))
        results = []
        for r in rows:
            tick = r["tick"]
            original = g["decisions"][tick]
            key = original["reply"]
            check(key==r["choices"]["usual"],"Different carry button")
            text,options = context(original["state"],key)
            picked = cache.choose(text,SYSTEM)
            check(picked in options and set(options)==set(r["arms"]),"Unoffered native action")
            results.append(dict(seed=g["seed"],tick=tick,choice=picked,usual=key,
                                outcomes=r["arms"][picked]["outcomes"],text=text))
        save(dest,results)
        return results
    try:
        with ThreadPoolExecutor(3) as pool:
            records = [r for rs in pool.map(one,paths) for r in rs]
    finally:
        cache.db.close()
        for c in cache.specialists.values():
            c.db.close()
    totals = Counter()
    for r in records:
        totals.update({k:int(r["outcomes"][k]) for k in ("lost_1s","lost_3s","secure_outlet_3s","controlled_exit_8s",
                                                        "goals_for","goals_against")})
        totals["changed"] += r["choice"]!=r["usual"]
    return records,totals


def main():
    OUT.mkdir(exist_ok=True)
    parent = BASE/"design.json"
    frozen_json(OUT/"design.json",dict(source=signature(parent),context=signature(Path(__file__)),system=SYSTEM,
        method="Keep the native alternatives, system prompt, menu order and eight-second continuation fixed. "
        "Add the visible approaching rival and the carrier's velocity relative to the intended carry. "
        "Apply the identical two-set loss, outlet, exit, goal and minimum-change criteria."))
    report = {}
    for group,files in read(parent)["fixtures"].items():
        rows,b = evaluate(group,[Path(f) for f in files])
        while not (BASE/"results.json").exists() or group not in read(BASE/"results.json"):
            sleep(2)
        original = read(BASE/"results.json")[group]
        check(len(rows)==original["situations"],"Missing positions")
        a = original["groups"]["usual"]
        passed = b["changed"]>=5 and b["lost_3s"]<a["lost_3s"] and b["goals_against"]<=a["goals_against"] and all(
            b[k]>=a[k] for k in ("secure_outlet_3s","controlled_exit_8s","goals_for"))
        report[group] = dict(situations=len(rows),original=a,with_approach=b,passed=passed)
        save(OUT/"results.json",report)
        print(group,report[group],flush=True)
    save(OUT/"decision.json",dict(advance=all(r["passed"] for r in report.values())))


if __name__=="__main__":
    main()
