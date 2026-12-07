"""Estimate how often nearby outfield cover actually secures loose and opponent-held balls."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

from audit_keeper_cover_races import inspect
from match_store import save
from test_hosted_restart_switch import OUT as ARCHIVE
from test_restart_mark_full_transfer import OUT


def totals(events):
    data={}
    for name,group in (("loose",[r for r in events if r["forecast"]["loose"]]),
                       ("carried",[r for r in events if not r["forecast"]["loose"]])):
        c=Counter()
        for e in group:
            outfielder=e["first_home_owner"]
            c.update(chances=1,named=outfielder==e["forecast"]["shirt"],
                     any_outfielder=outfielder is not None and outfielder!=0,keeper=outfielder==0,
                     got_close=e["within_2_5m"],goal=e["conceded_5s"])
        data[name]=c
    return data


if __name__=="__main__":
    past=[r for name in ("development","confirmation") for r in json.loads(
        (ARCHIVE/"keeper-cover"/(name+".json")).read_text())["events"]]
    paths=sorted((OUT/"development/usual").glob("match-*.json"))
    with ProcessPoolExecutor(max_workers=3) as pool:
        new=[r for spells in pool.map(inspect,paths) for r in spells]
    stats={"earlier":totals(past),"recent":totals(new)}
    save(OUT/"keeper-cover-by-possession.json",dict(stats=stats,recent=new))
    print(stats)
