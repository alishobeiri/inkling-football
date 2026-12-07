"""Test a selective handover on all carry warnings, then qualify the frozen context in full games."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep

from compare_clean_defenses import frozen_json
from compare_outcomes_for_box_carries import report
from hand_off_the_runner_from_the_wrong_side import SYSTEM,menu
from hard_evals import check,read,signature,verified_game
from match_store import save
from play_defensive_context_through_full_time import main as play,settings,study
from replay_box_entry_choices import OUT as REPLAYS,fixtures
from test_counterattack_outlet_context import cached_player
from test_press_or_switch_on_carries import OUT as OPPORTUNITIES


POLICY="handoff-trailing-marker"
OUT=REPLAYS/POLICY


def predict(item):
    path,group,cache=item
    dest=OUT/group/path.name
    source=OPPORTUNITIES/group/path.name
    hashes=[signature(path),signature(source)]
    if dest.is_file():
        saved=read(dest)
        check(saved["hashes"]==hashes,"Carry fixtures changed")
        return saved
    group_source=read(source)
    check(hashes[0]==group_source["trace_sha256"],"Different opportunity trace")
    game=verified_game(path.parent,group_source["seed"])
    decisions=[]
    for e in group_source["cases"]:
        row=game["decisions"][e["tick"]]
        key=row["reply"]
        check(key==e["usual"],"Different underlying action")
        text=menu(row["state"],key)
        chosen=cache.choose(text,SYSTEM) if text else key
        check(chosen in (key,"w"),"Unknown handover choice")
        decisions.append(dict(tick=e["tick"],offered=bool(text),chosen=chosen,observation=text))
    result=dict(seed=game["seed"],hashes=hashes,decisions=decisions)
    save(dest,result)
    return result


def grade(group,paths,games):
    while not all((REPLAYS/group/p.name).exists() for p in paths):
        sleep(15)
    events=[]
    picks=[]
    where=[]
    for path,game in zip(paths,games,strict=True):
        data=read(REPLAYS/group/path.name)
        check(data["hashes"]["match"]==game["hashes"][0],"Different handover outcome trace")
        for e,d in zip(data["events"],game["decisions"],strict=True):
            check(e["tick"]==d["tick"],"Handover ticks differ")
            x=e["x"]
            expected=x[3]<0 and x[2]<=x[5] and e["buttons"]["usual"]!="w"
            check(expected==d["offered"],"Native position and live trigger disagree")
            events.append(e)
            picks.append("switch" if d["chosen"]!=e["buttons"]["usual"] else "usual")
            where.append("switch" if d["offered"] else "usual")
    card=report(events,picks)
    sensitive=Counter()
    for e,off,arm in zip(events,where,picks,strict=True):
        if off=="usual":
            continue
        u,s=(e["arms"][k]["conceded"] for k in ("usual","switch"))
        if s!=u:
            sensitive.update(switch_only_safe=int(u),switch_only_unsafe=int(s),
                             recognized_save=int(u and arm=="switch"),avoided_harm=int(s and arm=="usual"))
    result=dict(matches=len(paths),offers=where.count("switch"),if_all_offers_taken=report(events,where),
                inkling=card,disagreements=sensitive)
    save(OUT/(group+"-result.json"),result)
    print(group,result,flush=True)
    return card["passed"]


def main():
    groups={k:v for k,v in fixtures().items() if k in ("public","archived")}
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(coach=settings(POLICY),source=signature(REPLAYS/"design.json"),evaluator=signature(Path(__file__)),
        fixtures={g:list(map(str,ps)) for g,ps in groups.items()},
        method="The public failures motivated this hypothesis. Offer switching only when @ is the nearest outfielder "
               "but is behind the runner along the direct line to goal. Inkling may keep its normal action. Grade "
               "all warnings, including unchanged play. Require fewer five-second concessions and preserve secure "
               "regains and goals for before spending full matches. Check independent archived fixtures as well."))
    with ThreadPoolExecutor(1) as matches:
        trial=None
        for group in ("public","archived"):
            paths=groups[group]
            (OUT/group).mkdir(exist_ok=True)
            cache=cached_player(paths[0].parent)
            try:
                with ThreadPoolExecutor(3) as pool:
                    games=list(pool.map(predict,[(p,group,cache) for p in paths]))
            finally:
                cache.db.close()
                for specialist in cache.specialists.values():
                    specialist.db.close()
            passed=grade(group,paths,games)
            if group=="public" and passed:
                trial=matches.submit(play,POLICY)
            if group=="archived" and passed and trial is not None:
                trial.result()
                if read(study(POLICY)/"scorecard.json")["passed"]:
                    check(settings(POLICY+"-archive")==read(OUT/"design.json")["coach"],"Candidate changed")
                    play(POLICY+"-archive")
        if trial is not None:
            trial.result()


if __name__=="__main__":
    main()
