"""Test reading the current contest's width at each opportunity on identical hard fixtures."""
from concurrent.futures import ThreadPoolExecutor
import json
import shutil

from compare_clean_defenses import frozen_json
from match_analysis import score_totals
from match_store import load_match,save
from play_opening_contact_option import OUT as FIRST, read
from learn_clean_opening_option import better
from qualify_inkling import file_hash
from shot_preparation import metres
from summarize_hard_defense_rl import compare
from test_carrier_only_contact import fixture_group
from test_contact_refresh import LEDGER, OUT as PRIOR

OUT=FIRST.parent/"local-width"


def profiles():
    base=LEDGER/read(PRIOR/"design.json")["incumbent"]
    assert read(FIRST/"design.json")["base_sha256"]==file_hash(base/"features.json")
    donor=PRIOR/"players/level_score";dest=OUT/"player";dest.mkdir(parents=True,exist_ok=True)
    frozen_json(OUT/"design.json",dict(base=str(base.relative_to(LEDGER)),screen=list(range(19465,19505)),
        confirmation=list(range(19545,19585)),mechanism="Apply the previously learned 22-metre width criterion to each contested ball while scoreless. Compare against the exact original player on the unchanged forty seeds used to test the opening-only option. Require no fewer wins or clean wins, no more conceded, at least 95% of goals scored, and a strict improvement. Independently confirm before promotion; compare with any newly promoted incumbent before replacing it."))
    features=read(donor/"features.json");features["lead_contact"]["local_width_threshold_m"]=22
    frozen_json(dest/"features.json",features)
    for n in ("sampler-checkpoint.txt","tactics.txt"):
        if not (dest/n).exists():shutil.copyfile(donor/n,dest/n)
        assert file_hash(base/n)==file_hash(dest/n)
    return base,dest


def stage(name,base,profile):
    reused=name=="screen"
    start=19465 if reused else 19545
    jobs=[];folders=[]
    for part,first in (("a",start),("b",start+20)):
        group=name+"-"+part;seeds=list(range(first,first+20))
        incumbent=(FIRST if reused else OUT)/group/"current";new=OUT/group/"local"
        folders.append((seeds,incumbent,new))
        if not reused:jobs.append((base,incumbent,seeds))
        jobs.append((profile,new,seeds))
    with ThreadPoolExecutor(4) as pool:list(pool.map(fixture_group,jobs))
    seq={"current":[],"local":[]};different=offers=changes=0
    for seeds,current,new in folders:
        for folder,source in ((current,base),(new,profile)):
            assert file_hash(folder/"features.json")==file_hash(source/"features.json")
            assert sorted(r["seed"] for r in read(folder/"verified-decisions.json") if r["verified_decisions"]==3001)==seeds
        for seed in seeds:
            a,b=[load_match(d/f"match-{seed}.json") for d in (current,new)]
            seq["current"].append(a["score"]);seq["local"].append(b["score"])
            for r in b["decisions"]:
                if r["state"]["score"]==[0,0] and (tag:=r.get("lead_contact")):
                    assert abs(metres(r["state"]["ball"])[1])<=22
                    offers+=1;changes+=tag["original"]!=r["reply"]
            for x,y in zip(a["decisions"],b["decisions"],strict=True):
                assert x["state"]==y["state"]
                if x["reply"]!=y["reply"]:different+=1;break
    stats={k:score_totals(v) for k,v in seq.items()}
    report=dict(totals=stats,scores=seq,passed=bool(different and better(stats["current"],stats["local"])),
                offers=offers,changes=changes,changed_matches=different,
                paired=compare(dict(usual=seq["current"],trained=seq["local"]),"usual"))
    frozen_json(OUT/(name+".json"),report);return report


def main():
    base,local=profiles();screen=stage("screen",base,local)
    repeat=stage("repeat",base,local) if screen["passed"] else None
    qualified=bool(repeat and repeat["passed"])
    ledger=read(LEDGER/"selection.json")
    promote=qualified and (LEDGER/ledger["player"]) in (base,local)
    result=dict(screen=screen["totals"],repeat=repeat["totals"] if repeat else None,promoted=promote,qualified=qualified)
    frozen_json(OUT/"decision.json",result)
    if promote:ledger.update(player=str(local.relative_to(LEDGER)),prior_player=str(base.relative_to(LEDGER)),
        selected="Scoreless coaching at central contests",feature_sha256=file_hash(local/"features.json"),
        reason="Passed independent full hard-match clean-win and scoring criteria on two fresh fixture sets.",
        paired_report=str((OUT/"decision.json").relative_to(LEDGER)))
    ledger["latest_local_width"]=str((OUT/"decision.json").relative_to(LEDGER))
    save(LEDGER/"selection.json",ledger);print(json.dumps(result),flush=True)


if __name__=="__main__":main()
