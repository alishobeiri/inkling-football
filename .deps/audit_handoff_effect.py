"""Measure regains and concessions after the first changed decision in otherwise identical matches."""
from collections import Counter
import json
import sys

from compare_hard_archives import OUT as ARCHIVE, SEEDS
from match_store import load_match, save
from pass_handoff import situation
from probe_pass_handoff import OUT


def outcome(game, tick):
    rows = game["decisions"] + [dict(state=game["final_state"])]
    start = rows[tick]["state"]
    horizon = min(tick+120,len(rows)-1)
    regain = None
    for i in range(tick+1,horizon+1):
        state = rows[i]["state"]
        if state["mode"]!="normal" or state["score"]!=start["score"]:
            break
        if state["possession"][0] == 0:
            regain = i-tick
            break
    end = rows[horizon]["state"]
    return dict(next_shirt=rows[tick+1]["state"]["active"],regain=regain,followed_5s=tick+50<len(rows),
                goals_for=end["score"][0]-start["score"][0],goals_against=end["score"][1]-start["score"][1])


def main(stage):
    levels = {}
    for level,seeds in SEEDS[stage].items():
        for folder in sorted((OUT/stage/level).iterdir()):
            if not folder.is_dir() or folder.name=="usual":
                continue
            data = []
            counts = {"usual":Counter(),folder.name:Counter()}
            for seed in seeds:
                name = f"match-{seed}.json"
                root = ARCHIVE/stage/level/"usual"
                if not (root/name).exists():
                    root = OUT/stage/level/"usual"
                a,b = [load_match(p/name) for p in (root,folder)]
                for i,(l,r) in enumerate(zip(a["decisions"],b["decisions"],strict=True)):
                    assert l["state"] == r["state"]
                    if l["action"] == r["action"]:
                        continue
                    f = situation(b,i)
                    assert f is not None
                    results = {m:outcome(g,i) for m,g in (("usual",a),(folder.name,b))}
                    data.append(dict(seed=seed,tick=i,old=l["reply"],new=r["reply"],candidate=f,results=results))
                    for m,x in results.items():
                        counts[m].update(changes=1,switch_to_nearest=x["next_shirt"]==f["nearest"],
                                         five_second_windows=x["followed_5s"],
                                         regained_in_5s=x["followed_5s"] and x["regain"] is not None and x["regain"]<=50,
                                         goals_for=x["goals_for"],goals_against=x["goals_against"])
                    break
            levels.setdefault(level,{})[folder.name] = dict(paired=counts,examples=data)
            print(level,folder.name,counts,flush=True)
    save(OUT/(stage+"-first-changes.json"),levels)


if __name__=="__main__":
    main(sys.argv[1])
