"""Qualify a learned early defensive warning with the current hosted player on matched hard fixtures."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import sys

from compare_clean_defenses import frozen_json
from fit_crowded_regain_warning import OUT as STUDY, LEDGER
from match_analysis import score_totals
from match_store import load_match, save
from qualify_inkling import file_hash
from sampling_protocol import MENU_SUFFIX
from summarize_hard_defense_rl import compare
from test_carrier_only_contact import fixture_group

OUT = STUDY/"full-matches"
STAGES = {"screen": 19385, "repeat": 19425}


def read(path):
    return json.loads(path.read_text())


def design():
    OUT.mkdir(exist_ok=True)
    current = read(LEDGER/"selection.json")
    manifest = OUT/"design.json"
    base = LEDGER/(read(manifest)["incumbent"] if manifest.exists() else current["player"])
    frozen_json(manifest, dict(incumbent=str(base.relative_to(LEDGER)), sha256=file_hash(base/"features.json"),
        seeds={name:list(range(start,start+40)) for name,start in STAGES.items()},
        comparison="In both arms the hosted model chooses each action. Add a second movement choice before a possible contested defensive regain. Keep the incumbent's original button available. Use ordinary development replays to choose up to two distinct types of approach. Astra and Fable see only development evidence.",
        gate="On 40 fresh paired full hard fixtures require no fewer wins or clean wins, no more conceded, and at least 95 percent of incumbent goals scored. Require a strict improvement in wins, clean wins or concessions and an observed decision change. Repeat independently on 40 further fresh paired fixtures before selecting."))
    return base


def prepare_candidate(base):
    dest = OUT/"player"
    dest.mkdir(exist_ok=True)
    model = read(STUDY/"warning.json")
    coaching = STUDY/"coaching"
    feature = read(base/"features.json")
    feature["lead_contact"]["crowded_warning"] = dict(
        model=dict(heads={k:model["heads"][k] for k in ("early","brief")}, thresholds=model["thresholds"]),
        approaches=read(coaching/"evidence.json")["approaches"],
        system="You control the outfielder marked @. Our goal is left. "
               +(coaching/"fable.txt").read_text().strip()+" Choose one displayed button."+MENU_SUFFIX)
    frozen_json(dest/"features.json", feature)
    for n in ("sampler-checkpoint.txt","tactics.txt"):
        if not (dest/n).exists():shutil.copyfile(base/n,dest/n)
        assert file_hash(dest/n)==file_hash(base/n)
    return dest


def run_arm(stage,arm,profile,folder=OUT,starts=STAGES):
    start=starts[stage]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(fixture_group,(profile,folder/(stage+"-"+part)/arm,list(range(n,n+20))))
              for n,part in ((start,"a"),(start+20,"b"))]
        for j in jobs:j.result()


def assess(stage,root=OUT,starts=STAGES,baseline_root=None,criterion=None):
    scores={"current":[],"warning":[]}
    changed=0
    choices=Counter()
    for i in range(40):
        seed=starts[stage]+i;group=stage+("-a" if i<20 else "-b")
        folders={"current":(baseline_root or root)/group/"current","warning":root/group/"warning"}
        games={a:load_match(folders[a]/f"match-{seed}.json") for a in scores}
        for arm,game in games.items():
            verified=read(folders[arm]/"verified-decisions.json")
            assert any(r["seed"]==seed and r["verified_decisions"]==3001 for r in verified)
            scores[arm].append(game["score"])
        for row in games["warning"]["decisions"]:
            if tag:=row.get("crowded_warning"):
                assert row["reply"] in tag["options"]
                choices.update(offers=1,changes=int(tag["original"]!=row["reply"]))
        for a,b in zip(games["current"]["decisions"],games["warning"]["decisions"],strict=True):
            assert a["state"]==b["state"]
            if a["reply"]!=b["reply"]:
                assert b["crowded_warning"]["original"]==a["reply"]
                changed+=1
                break
    totals={a:score_totals(ss) for a,ss in scores.items()}
    a,b=totals["current"],totals["warning"]
    passed=bool(changed and b["wins"]>=a["wins"] and b["clean_wins"]>=a["clean_wins"] and
                b["goals_against"]<=a["goals_against"] and b["goals_for"]>=.95*a["goals_for"] and
                (b["wins"]>a["wins"] or b["clean_wins"]>a["clean_wins"] or b["goals_against"]<a["goals_against"]))
    if criterion is not None:passed=bool(changed and criterion(a,b))
    report=dict(totals=totals,scores=scores,choices=choices,changed_matches=changed,passed=passed,
                paired=compare(dict(usual=scores["current"],trained=scores["warning"]),"usual"))
    frozen_json(root/(stage+".json"),report)
    return report


def final():
    base=design();player=prepare_candidate(base)
    screen=assess("screen");repeat=None
    if screen["passed"]:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(run_arm,"repeat",name,path) for name,path in (("current",base),("warning",player))]
            for j in jobs:j.result()
        repeat=assess("repeat")
    selected=bool(repeat and repeat["passed"])
    result=dict(screen=screen["totals"],repeat=repeat["totals"] if repeat else None,
                promoted=selected,changed_matches=screen["changed_matches"],choices=screen["choices"])
    frozen_json(OUT/"decision.json",result)
    ledger=read(LEDGER/"selection.json")
    assert (LEDGER/ledger["player"]).resolve() in (base.resolve(),player.resolve())
    if selected:
        ledger.update(prior_player=str(base.relative_to(LEDGER)),player=str(player.relative_to(LEDGER)),
            selected="Early movement warning for a crowded defensive regain",feature_sha256=file_hash(player/"features.json"),
            reason="Independent hard full-match confirmation of gains in clean results.",paired_report=str((OUT/"decision.json").relative_to(LEDGER)))
    ledger.update(latest_assessment=str((OUT/"decision.json").relative_to(LEDGER)),crowded_regain_warning=str((STUDY/"warning-validation.json").relative_to(LEDGER)))
    save(LEDGER/"selection.json",ledger)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="final":
        final()
    else:
        base=design();arm=sys.argv[1]
        run_arm("screen",arm,base if arm=="current" else prepare_candidate(base))
