"""Isolate what the native switch actually does on the four eligible goalkeeper rebounds."""
from pathlib import Path
import json
import sys
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,CACHE
from evaluate_inkling import DecisionCache
from match_store import save
from probe_moving_short_target import engine
from test_parry_handoff import GROUPS,OUT as PREVIOUS
from trace_native_concessions import source

OUT=PREVIOUS/"single-switch-diagnostic"

def switch(rows,i,k,f,ask):
    assert k==f["key"] and "w" in f["options"]
    return "w"

def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Inkling chose its current direction on every offered switch after a parry. For diagnosis only, press the native switch exactly once from each identical state and then resume genuine hosted Inkling play. Check which shirt the game selects on the very next step, how often it matches the expected nearest defender, and whether the team regains possession or concedes. These are forced-action replays, separate from model-chosen controls and full-match results."))
    results=[]
    for stage in GROUPS:
        rs=json.loads((PREVIOUS/(stage+".json")).read_text())["events"]
        es=[r["event"] for r in rs if "w" in r["event"]["options"]]
        save(OUT/(stage+"-positions.json"),es)
        if not es:continue
        src=source(stage);db=DecisionCache(CACHE,"",(src/"sampler-checkpoint.txt").read_text().strip())
        try:r=collect([src/f"match-{n}.json" for n in sorted({e["seed"] for e in es})],stage,db,OUT,__file__)
        finally:db.db.close()
        assert len(r)==len(es);results.extend(r)
    expected=sum(r["outcomes"]["switch_once"]["active"][1]==r["event"]["best"] for r in results)
    changed=sum(r["outcomes"]["switch_once"]["active"][1]!=r["outcomes"]["usual"]["active"][1] for r in results)
    scores={k:sum(r["outcomes"][k]["ga"] for r in results) for k in ("usual","switch_once")}
    save(OUT/"result.json",dict(cases=len(results),landed_on_expected=expected,changed_next_shirt=changed,conceded=scores,events=results));print(len(results),expected,changed,scores)

if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:engine(Path(sys.argv[2]),sys.argv[3],opening=switch,output=OUT,variant="switch_once",measure_defense=True)
    else:main()
