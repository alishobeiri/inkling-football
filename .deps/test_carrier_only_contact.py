"""Prospectively test the learned scoreless carrier condition against the selected match player."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import shutil
import subprocess
from time import monotonic, sleep

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT, play
from match_analysis import score_totals
from match_store import load_match, save
from qualify_inkling import file_hash
from summarize_hard_defense_rl import compare
from test_contact_refresh import LEDGER, OUT as MAIN

OUT=MAIN/"carrier-only-matches"
GROUPS={"screen":19305,"repeat":19345}


def read(p):return json.loads(p.read_text())


def prepare():
    OUT.mkdir(exist_ok=True)
    results=read(MAIN/"scoreless-action-returns/report.json")
    assert results["rule"]==dict(field="opponent_owner",cut=.5,left="usual",right="coached")
    screened=results["groups"]
    assert all(x["gate"]["gf"]-x["gate"]["ga"] > x["usual"]["gf"]-x["usual"]["ga"] for x in screened.values())
    # The earlier combined possession/score criterion stays recorded in its own study.
    frozen_json(OUT/"design.json",dict(groups={g:list(range(s,s+40)) for g,s in GROUPS.items()},
        mechanism="At 0-0, show the existing coach's first-touch advice only when the opponent still owns the ball. Preserve the original clean-lead prompt. No manual action is imposed.",
        reason="The short-window possession screen failed by one secured possession in the holdout. The learned rule nevertheless improved goal difference against the usual action on both sets. Independently measure the user's primary goal in previously unplayed full hard fixtures.",
        criterion="Use the incumbent selected by the preceding independent full-match repeat. Require no fewer wins or clean wins, no more goals conceded and at least 95 percent as many scored. Also require more wins, more clean wins, or fewer concessions. Any candidate must independently meet these requirements again on forty further fresh fixtures."))
    dest=OUT/"candidate";dest.mkdir(exist_ok=True)
    base=MAIN/"players/level_score";fs=read(base/"features.json")
    fs["lead_contact"]["scoreless_carrier_only"]=True
    frozen_json(dest/"features.json",fs)
    for n in ("sampler-checkpoint.txt","tactics.txt"):
        if not (dest/n).exists():shutil.copyfile(base/n,dest/n)
        assert file_hash(dest/n)==file_hash(base/n)
    deadline=monotonic()+1500
    while not (MAIN/"decision.json").exists():
        if monotonic()>deadline:raise TimeoutError("Previous independent repeat has not finished")
        sleep(4)
    decision=read(MAIN/"decision.json")
    chosen=MAIN/"players"/decision["selected"] if decision["promoted"] else LEDGER/read(MAIN/"design.json")["incumbent"]
    ledger=read(LEDGER/"selection.json")
    current=LEDGER/ledger["player"]
    assert current.resolve() in (chosen.resolve(),dest.resolve())
    frozen_json(OUT/"comparison-player.json",dict(player=str(chosen.relative_to(LEDGER)),sha256=file_hash(chosen/"features.json")))
    return {"current":chosen,"carrier_only":dest}


def fixture_group(job):
    profile,dest,seeds=job
    summary=play(dest,"hard","usual",seeds,"frozen",None,None,None,profile)
    subprocess.run([str(ROOT/".football/bin/python"),str(ROOT/".deps/play_hard_defense_rl.py"),"--verify",str(dest)],check=True)
    assert sorted(x["seed"] for x in read(dest/"verified-decisions.json") if x["verified_decisions"]==3001)==seeds
    print(dest.parent.name,dest.name,score_totals(summary["scores"]),flush=True)


def stage(name,profiles):
    start=GROUPS[name]
    groups={name+"-a":list(range(start,start+20)),name+"-b":list(range(start+20,start+40))}
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(fixture_group,(p,OUT/g/m,seeds)) for g,seeds in groups.items() for m,p in profiles.items()]
        for j in as_completed(jobs):j.result()
    scores={a:[] for a in profiles};usage={a:Counter() for a in profiles};different=0
    for group,seeds in groups.items():
        for seed in seeds:
            games={}
            for arm in profiles:
                game=load_match(OUT/group/arm/f"match-{seed}.json");games[arm]=game
                scores[arm].append(game["score"])
                for row in game["decisions"]:
                    if row["state"]["score"]==[0,0] and (tag:=row.get("lead_contact")):
                        if arm=="carrier_only":assert row["state"]["possession"][0]==tag["phase"]==1
                        usage[arm].update(offered=1,changed=int(row["reply"]!=tag["original"]))
            for tick,(a,b) in enumerate(zip(games["current"]["decisions"],games["carrier_only"]["decisions"],strict=True)):
                assert a["state"]==b["state"]
                if a["reply"]!=b["reply"]:
                    assert any(r.get("lead_contact") for r in (a,b))
                    if a["state"]["score"]!=[0,0]:
                        assert any(row["state"]["score"]==[0,0] and row.get("lead_contact") for game in games.values()
                                   for row in game["decisions"][max(0,tick-17):tick])
                    different+=1;break
    totals={a:score_totals(v) for a,v in scores.items()};a,b=totals["current"],totals["carrier_only"]
    passed=bool(different and b["wins"]>=a["wins"] and b["clean_wins"]>=a["clean_wins"] and
                b["goals_against"]<=a["goals_against"] and b["goals_for"]>=.95*a["goals_for"] and
                (b["wins"]>a["wins"] or b["clean_wins"]>a["clean_wins"] or b["goals_against"]<a["goals_against"]))
    out=dict(totals=totals,scores=scores,usage=usage,changed_matches=different,passed=passed,
             paired=compare(dict(usual=scores["current"],trained=scores["carrier_only"]),"usual"))
    frozen_json(OUT/(name+".json"),out)
    return out


def main():
    profiles=prepare()
    screen=stage("screen",profiles)
    repeat=stage("repeat",profiles) if screen["passed"] else None
    promoted=bool(repeat and repeat["passed"])
    report=dict(screen=screen["totals"],repeat=repeat["totals"] if repeat else None,promoted=promoted,
                incumbent=str(profiles["current"].relative_to(LEDGER)))
    if repeat:
        report["pooled"]={a:score_totals(screen["scores"][a]+repeat["scores"][a]) for a in profiles}
    frozen_json(OUT/"decision.json",report)
    current=read(LEDGER/"selection.json")
    if promoted:
        base=profiles["current"];new=profiles["carrier_only"]
        assert (LEDGER/current["player"]).resolve() in (base.resolve(),new.resolve())
        current.update(player=str(new.relative_to(LEDGER)),prior_player=str(base.relative_to(LEDGER)),
                       selected="First-touch advice when their player owns the ball at 0-0",
                       feature_sha256=file_hash(new/"features.json"),
                       reason="Passed full-match scoring and clean-win criteria on two independent hard fixture sets.",
                       paired_report=str((OUT/"decision.json").relative_to(LEDGER)))
    current.update(latest_assessment=str((OUT/"decision.json").relative_to(LEDGER)))
    save(LEDGER/"selection.json",current)
    print(json.dumps(report),flush=True)


if __name__=="__main__":main()
