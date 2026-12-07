"""Count which opponents had the last recorded possession before goals and box entries."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from audit_attack_origins import origins
from audit_running_balls import fixtures
from branch_guard_receiver import FRESH, OUT, groups
from match_store import load_match, save


def inspect(path):
    game=load_match(path)
    phases,goals=origins(game)
    last=Counter()
    box=Counter()
    for phase in phases:
        if phase["receivers"]:
            n=phase["receivers"][-1]
            if phase["box"]:
                box[n]+=1
            last[n]+=phase["goals"]
    return goals,last,box


if __name__=="__main__":
    report={}
    for stage,paths in (("archive",fixtures()),("reserved",groups()["test"]),("fresh",sorted(FRESH.glob("match-*.json")))):
        total=0
        last=Counter()
        box=Counter()
        with ProcessPoolExecutor(max_workers=4) as pool:
            for goals,a,b in pool.map(inspect,paths):
                total+=goals
                last.update(a)
                box.update(b)
        report[stage]=dict(matches=len(paths),conceded=total,attributed=sum(last.values()),last_possession=last,
                           final_holder_in_box_attacks=box)
    save(OUT/"opponents-before-goals.json",report)
    print({k:(v["matches"],v["conceded"],v["attributed"]) for k,v in report.items()})
