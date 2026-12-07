"""Measure outcomes after the keeper first controls a ball with a challenger approaching."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import sys

from audit_running_balls import fixtures
from branch_box_approach import OUT as BOX, groups
from keeper_closing_time import closing_threat
from keeper_first_contact import contact
from match_store import load_match, save

OUT = BOX.parent / "keeper-under-pressure"


def events(path,on_contact=False):
    g = load_match(path)
    rows = g["decisions"]
    found = []
    for i in range(1, len(rows) - 120):
        s = rows[i]["state"]
        if on_contact:
            threat = contact(rows,i)
        else:
            if s["active"] != 0 or s["possession"] != [0, 0]:
                continue
            prev = rows[i - 1]["state"]
            if prev["active"] == 0 and prev["possession"] == [0, 0] and prev["mode"] == "normal":
                continue
            threat = closing_threat(s)
        if not threat:
            continue
        decision = rows[i]["reply"]
        first = None
        release = None
        owned = s["possession"] == [0,0]
        for t in range(i + 1, i + 121):
            z = rows[t]["state"]
            if z["score"] != s["score"] or z["mode"] != "normal":
                if first is None:
                    first = "goal against" if z["score"][1] > s["score"][1] else "stoppage"
                break
            if release is None and owned and z["possession"] != [0, 0]:
                release = t - i
            owned = owned or z["possession"] == [0,0]
            if z["possession"][0] == 1:
                first = "opponent"
                break
            if z["possession"][0] == 0 and z["possession"][1] != 0:
                first = "teammate"
                break
        final = rows[i + 120]["state"]["score"]
        found.append(dict(seed=g["seed"], tick=i, **threat, button=decision, release=release,
                          first=first, gf=final[0]-s["score"][0], ga=final[1]-s["score"][1]))
    return found


def extra_sets():
    from branch_box_approach import PARENT
    from fit_shooting_lane import archive
    cp=(PARENT/"sampler-checkpoint.txt").read_text()
    archives=[p for p in archive() if (p.parent/"sampler-checkpoint.txt").is_file()
              and (p.parent/"sampler-checkpoint.txt").read_text()==cp]
    return {label:[p for i,p in enumerate(archives) if (i%3==2)==reserved]
            for label,reserved in (("extra-fit",False),("extra-holdout",True))}


def main():
    OUT.mkdir(exist_ok=True)
    sets = extra_sets() if "--extra" in sys.argv else dict(development=fixtures(), reserved=groups()["test"])
    assert len({p.name for v in sets.values() for p in v}) == sum(map(len,sets.values()))
    contact_test="--contact" in sys.argv
    for name, paths in sets.items():
        with ProcessPoolExecutor(max_workers=4) as pool:
            cases = [r for found in pool.map(events,paths,[contact_test]*len(paths)) for r in found]
        counts = Counter(cases=len(cases), matches=len(paths), gf=sum(r["gf"] for r in cases),
                         ga=sum(r["ga"] for r in cases))
        counts.update(r["first"] or "undecided" for r in cases)
        save(OUT / (("contact-" if contact_test else "") + name + "-opportunities.json"), dict(counts=counts,cases=cases))
        print(name,counts,flush=True)


if __name__ == "__main__":
    main()
