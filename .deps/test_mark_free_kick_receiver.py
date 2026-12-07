"""Compare tight and deeper goal-side marking of the visible long free-kick target."""
from functools import lru_cache
from pathlib import Path
from random import Random
import json
import fcntl
import shutil
import subprocess
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from compare_numeric_pass_roles import qualifies
from compare_regain_first_headings import player as incumbent,run
import compare_space_before_pass as replay
from evaluate_inkling import DecisionCache
from match_store import save
from restart_mark_runner import choice,delivery,SYSTEM
from test_hosted_restart_switch import BASE,known_events
from verify_restart_recipient import OUT,PARENT

MODES=("usual","tight","screen")
SEEDS={"development":list(range(18585,18605)),"confirmation":list(range(18605,18625))}


@lru_cache(maxsize=2)
def settings(mode):
    return dict(depth_m={"tight":2,"screen":5}[mode],
                flight=json.loads((PARENT/"flight-model.json").read_text()))


@lru_cache(maxsize=4)
def player(mode):
    base=BASE/"player"
    if mode=="usual":
        return base
    if mode=="official":
        return incumbent("space")
    dest=OUT/"players"/mode
    dest.mkdir(parents=True,exist_ok=True)
    fs=json.loads((base/"features.json").read_text())
    fs["passing_target_comparison"].update(restart_mark=settings(mode),restart_mark_system=SYSTEM)
    frozen_json(dest/"features.json",fs)
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        if not (dest/name).exists():
            shutil.copyfile(base/name,dest/name)
        assert (base/name).read_bytes()==(dest/name).read_bytes()
    return dest


def position(rows,seed,*,group):
    wanted=known_events()[seed] if group=="known" else None
    first={}
    for i,r in enumerate(rows[:-replay.HORIZON]):
        if wanted is not None and not wanted<=i<wanted+31:
            continue
        if r.get("target_comparison"):
            continue
        start=delivery(rows,i)
        if start is None or start in first or (wanted is not None and start!=wanted):
            continue
        if any(choice(rows,i,r["reply"],settings(m)) for m in MODES[1:]):
            first[start]=i
    if first:
        return Random(46792+seed).choice(list(first.values()))


def main():
    from dotenv import load_dotenv
    sources=[p for stage in SEEDS for p in sorted((BASE/stage/"danger_read").glob("match-*.json"))]
    known=set(known_events())
    groups={"known":[p for p in sources if int(p.stem[6:]) in known],
            "comparison":[p for p in sources if int(p.stem[6:]) not in known],
            "replication":sorted((PARENT/"development/usual").glob("match-*.json"))}
    assert list(map(len,groups.values()))==[4,36,20]
    assert len({p.name for paths in groups.values() for p in paths})==60
    for m in MODES:player(m)
    frozen_json(OUT/"design.json",dict(sources={g:list(map(str,v)) for g,v in groups.items()},seeds=SEEDS,system=SYSTEM,
        method="Freeze two marker depths, two and five metres toward our goal from the projected runner, at "
        "the release of an opposing long free kick. Offer a movement while the ball is loose and the active "
        "outfielder can cover without overriding a closer teammate already in place. Inkling chooses all buttons. "
        "Use the first actionable decision per kick and draw at most one kick per fixture, before seeing outcomes. "
        "Separate four known concessions, 36 other source fixtures and 20 independent fixtures. Measure who "
        "takes possession, clean two-second retention, opponent shots in eight seconds, a defender goal-side "
        "at first reception and all goals within thirty seconds (eighteen for selected historical goals). "
        "Prefer fewer goals against then fewer shots then more secure possessions on the 36 fixtures. "
        "Advance a changed player only with no extra goals against and an improvement in goals against, shots "
        "or secure first possessions there, plus no extra goals against or shots on the independent 20. "
        "Fresh full medium stages require strict improvement in clean wins or goals against against both "
        "the source and official incumbent without lower wins, clean wins, extra goals against or a scoring "
        "drop over 10 percent. Official medium requires twenty clean wins before hard."))
    load_dotenv(ROOT/".env")
    cache=DecisionCache(CACHE,"",(player("usual")/"sampler-checkpoint.txt").read_text().strip())
    reports={}
    try:
        for group,paths in groups.items():
            cases=collect(paths,group,cache,OUT,__file__)
            subprocess.run([str(ROOT/".football/bin/python"),str(ROOT/".deps/observe_marked_restarts.py"),group],check=True)
            report=json.loads((OUT/(group+"-contacts.json")).read_text())
            for m,d in report.items():
                d.update(changed_first_second=sum(c["arms"][m]["buttons"][:10]!=c["arms"]["usual"]["buttons"][:10] for c in cases),
                         goals=[sum(c["arms"][m]["goals"][k] for c in cases) for k in (0,1)])
            save(OUT/(group+".json"),report);reports[group]=report
            print(group,report,flush=True)
    finally:
        cache.db.close()
    stages=("comparison","replication")
    def eligible(m):
        for group in stages:
            old,new=reports[group]["usual"],reports[group][m]
            if new["changed_first_second"]<2 or new["goals"][1]>old["goals"][1]:
                return False
            if group=="comparison" and not (new["goals"][1]<old["goals"][1] or
                    new["opponent_shot_8s"]<old["opponent_shot_8s"] or new["our_secure_2s"]>old["our_secure_2s"]):
                return False
            if group=="replication" and new["opponent_shot_8s"]>old["opponent_shot_8s"]:
                return False
        return True
    def rank(m):
        d=reports["comparison"][m]
        return (d["goals"][1],d["opponent_shot_8s"],-d["our_secure_2s"])
    selected=min((m for m in MODES[1:] if eligible(m)),key=rank,default=None)
    save(OUT/"branch-decision.json",dict(selected=selected))
    if not selected:
        return
    for stage in SEEDS:
        run(stage,("usual",selected,"official"),OUT,SEEDS,player)
        data=json.loads((OUT/(stage+".json")).read_text());s=data["scores"]
        passed=bool(data["changes"][selected]) and all(qualifies(s[selected],s[m]) for m in ("usual","official"))
        save(OUT/(stage+"-against-both.json"),dict(candidate=selected,passed=passed))
        if not passed:
            return
    from qualify_defensive_trials import qualification
    from qualify_inkling import twenty_clean_wins
    path,score=qualification(OUT/"confirmation"/selected,"medium")
    save(OUT/"qualification.json",dict(path=str(path),result=score))
    if score["passed"] and twenty_clean_wins(score["scores"]):
        path,score=qualification(path,"hard")
        save(OUT/"hard-qualification.json",dict(path=str(path),result=score))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        group=sys.argv[3]
        replay.HORIZON=180 if group=="known" else 300
        path=Path(sys.argv[2])
        # Independent fixtures may be filled in parallel with the comparison group.
        with path.open("rb") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (OUT/group/path.name.replace("match-","seed-")).is_file():
                replay.engine(path,group,sample_event=lambda rows,seed:position(rows,seed,group=group),
                              output=OUT,modes=MODES,policy=player,phase_tag="restart_mark",receipt_metrics=True,
                              defensive_metrics=True,optional_modes=MODES[1:])
    elif sys.argv[1:]==["--replication-fixtures"]:
        from dotenv import load_dotenv
        load_dotenv(ROOT/".env")
        paths=[Path(p) for p in json.loads((OUT/"design.json").read_text())["sources"]["replication"]]
        cache=DecisionCache(CACHE,"",(player("usual")/"sampler-checkpoint.txt").read_text().strip())
        try:
            collect(paths,"replication",cache,OUT,__file__)
        finally:
            cache.db.close()
    else:
        main()
