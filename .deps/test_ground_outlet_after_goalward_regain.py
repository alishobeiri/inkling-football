"""Replay the low pass, a turn and the usual kick from visible first-touch outlet opportunities."""
from collections import Counter
from pathlib import Path
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from goalward_ground_outlet import SYSTEM, menu
from hard_evals import check, read
from match_store import save
from replay_hard_game_choices import measures
from replay_outlet_options_on_fresh_games import replay_menus
from test_counterattack_outlet_context import cached_player
from test_kicks_while_running_at_our_goal import PARENT


OUT=PARENT/"goalward-ground-outlet"


def cases(game):
    last=-80
    for t,row in enumerate(game["decisions"][:-80]):
        if t-last<80:
            continue
        offered=menu(row["state"],row["reply"])
        if offered:
            text,tag=offered
            tag["comparison_prompts"]={"hosted":(SYSTEM,text)}
            yield t,"ground outlet",text,text,tag
            last=t


def outcomes(states,opening):
    score=measures(states,opening)
    other=None
    for s in states[:30]:
        if s["mode"]!="normal" or s["score"]!=opening["score"]:
            break
        side,n=s["possession"]
        if side==1 or (side==0 and n!=opening["active"]):
            other=side
            break
    score.update(teammate_before_loss_3s=other==0,opponent_first_3s=other==1)
    return score


def main():
    OUT.mkdir(exist_ok=True)
    public = [PARENT/f"screen-{i}/current"/f"match-{s}.json" for i,b in
              enumerate(read(PARENT/"design.json")["screen"],1) for s in b]
    separate = [Path(p) for p in read(PARENT/"learned-goalward-exits/design.json")["fixtures"]["held"][:40]]
    groups={"public":public,"separate":separate}
    check(len({p.stem for ps in groups.values() for p in ps})==80,"Overlapping fixture sets")
    frozen_json(OUT/"design.json",dict(fixtures={k:[int(p.stem[6:]) for p in v] for k,v in groups.items()},
        method="On every live goalward run where Inkling plans a shot or loft and the current aim offers "
        "an onside outfielder, require >=2 m projected clearance along the ground route and >=3 m at the "
        "receiver. Exclude targets in the central goalmouth. Reset after 8 s to avoid overlapping futures. "
        "Compare native buttons for the original kick, upfield turn, and low pass. The hosted player chooses "
        "using mean token log probability over all three order positions. Require 3 actual pass selections "
        "on each set, no extra concessions, no lower goal difference and an increase in either goals prevented "
        "or teammate receipts before loss on each set."))
    report={}
    for phase,paths in groups.items():
        cache=cached_player(paths[0].parent)
        try:
            records=collect(paths,phase,cache,OUT,__file__)
        finally:
            cache.db.close()
            for sub in cache.specialists.values():sub.db.close()
        totals={}
        for name in ("usual","turn","low_pass","hosted"):
            c=Counter()
            for r in records:
                k=r["choices"][name]
                c.update(r["arms"][k]["outcomes"])
                c["passes"]+=int(k=="p")
            totals[name]=dict(c)
        report[phase]=dict(positions=len(records),groups=totals)
        save(OUT/"results.json",report)
        print(phase,report[phase],flush=True)
    def passed(result):
        a,b=(result["groups"][k] for k in ("usual","hosted"))
        return b.get("passes",0)>=3 and b["goals_against"]<=a["goals_against"] and (
            b["goals_for"]-b["goals_against"]>=a["goals_for"]-a["goals_against"]) and (
            b["goals_against"]<a["goals_against"] or b["teammate_before_loss_3s"]>a["teammate_before_loss_3s"])
    save(OUT/"decision.json",dict(advance=all(passed(v) for v in report.values())))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,cases,(),outcomes,
                     diagnostic_buttons=lambda tag:{"turn":tag["turn"],"low_pass":"p"})
    else:
        main()
