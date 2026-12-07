"""Prospectively test the scoreless coaching option learned from full-match goal difference."""
from concurrent.futures import ThreadPoolExecutor
import json
import shutil

from compare_clean_defenses import frozen_json
from learn_clean_opening_option import OUT as SOURCE, better
from match_analysis import score_totals
from match_store import load_match, save
from qualify_inkling import file_hash
from summarize_hard_defense_rl import compare
from test_carrier_only_contact import fixture_group
from test_contact_refresh import LEDGER, OUT as PRIOR

OUT=SOURCE/"prospective"
STARTS={"screen":19465,"repeat":19505}


def read(p):return json.loads(p.read_text())


def prepare():
    OUT.mkdir(exist_ok=True)
    result=read(SOURCE/"report.json")
    assert result["selected"]==dict(option="level_score",rule=["wide",22,"low"])
    assert all(g["passed"] for g in result["groups"].values())
    base=LEDGER/read(PRIOR/"design.json")["incumbent"]
    donor=PRIOR/"players/level_score"
    frozen_json(OUT/"design.json",dict(seeds={k:list(range(v,v+40)) for k,v in STARTS.items()},
        base=str(base.relative_to(LEDGER)),base_sha256=file_hash(base/"features.json"),
        method="Freeze the width rule learned and tested on earlier matches. When the first extra crowded-touch instruction is available at 0-0, use the coaches' instruction throughout scoreless play if ball width is at most 22 metres from the pitch centreline. If wider, retain the usual policy. The hosted Inkling model chooses every action. Compare on fresh complete paired hard games. Require no fewer wins and clean wins, no more conceded, and at least 95% of goals scored, with a strict win, clean-win or concession improvement. Confirm on forty further fresh fixtures before promotion."))
    dest=OUT/"player";dest.mkdir(exist_ok=True)
    fs=read(donor/"features.json");fs["lead_contact"]["opening_width_threshold_m"]=22
    frozen_json(dest/"features.json",fs)
    for n in ("sampler-checkpoint.txt","tactics.txt"):
        if not (dest/n).exists():shutil.copyfile(donor/n,dest/n)
        assert file_hash(base/n)==file_hash(dest/n)
    return {"current":base,"option":dest}


def stage(stage,players):
    start=STARTS[stage]
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(fixture_group,(p,OUT/(stage+"-"+part)/a,list(range(n,n+20))))
              for part,n in (("a",start),("b",start+20)) for a,p in players.items()]
        for j in jobs:j.result()
    scores={k:[] for k in players};uses=changes=firsts=0
    for n in range(start,start+40):
        folder=OUT/(stage+("-a" if n<start+20 else "-b"))
        games={a:load_match(folder/a/f"match-{n}.json") for a in players}
        for a,g in games.items():scores[a].append(g["score"])
        a,b=[games[k]["decisions"] for k in players]
        flags=[(j,r["opening_contact_plan"]) for j,r in enumerate(b) if "opening_contact_plan" in r]
        assert len(flags)<=1
        if flags:
            i,flag=flags[0];firsts+=1;uses+=flag["use"]
            assert all(a[j]["state"]==b[j]["state"] and a[j]["reply"]==b[j]["reply"] for j in range(i))
            assert b[i]["state"]==a[i]["state"] and b[i]["state"]["score"]==[0,0]
            from shot_preparation import metres
            assert flag["use"]==(abs(metres(b[i]["state"]["ball"])[1])<=22)
        changed=any(r["reply"]!=s["reply"] for r,s in zip(a,b,strict=True))
        if changed:assert flags and flags[0][1]["use"]
        else:assert games["current"]["final_state"]==games["option"]["final_state"]
        changes+=changed
    totals={a:score_totals(v) for a,v in scores.items()}
    r=dict(totals=totals,scores=scores,openings=firsts,enabled=uses,changed_matches=changes,
           passed=bool(changes and better(totals["current"],totals["option"])),
           paired=compare(dict(usual=scores["current"],trained=scores["option"]),"usual"))
    frozen_json(OUT/(stage+".json"),r);return r


def main():
    players=prepare();screen=stage("screen",players);repeat=stage("repeat",players) if screen["passed"] else None
    qualified=bool(repeat and repeat["passed"]);ledger=read(LEDGER/"selection.json")
    incumbent=LEDGER/ledger["player"]
    promoted=qualified and incumbent in players.values()
    result=dict(screen=screen["totals"],repeat=repeat["totals"] if repeat else None,promoted=promoted,
                qualified=qualified,changed_matches=screen["changed_matches"],enabled=screen["enabled"])
    frozen_json(OUT/"decision.json",result)
    if promoted:
        p=players["option"];ledger.update(player=str(p.relative_to(LEDGER)),prior_player=str(players["current"].relative_to(LEDGER)),
            selected="Scoreless movement context selected by the first contest's field position",feature_sha256=file_hash(p/"features.json"),
            reason="Verified prospective win and clean-result criteria on two consecutive fresh sets of forty full hard fixtures.",paired_report=str((OUT/"decision.json").relative_to(LEDGER)))
    ledger.update(latest_opening_option=str((OUT/"decision.json").relative_to(LEDGER)))
    save(LEDGER/"selection.json",ledger);print(json.dumps(result),flush=True)


if __name__=="__main__":main()
