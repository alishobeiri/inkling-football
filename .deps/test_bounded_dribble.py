"""Verify Inkling can release the sticky dribble button, then test brief close control on fresh fixtures."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from audit_new_qualifications import audit
from branch_runner_or_carrier import CACHE
from evaluate_inkling import DecisionCache
from match_store import load_match,save
from protect_carry import messages,stage
from sampling_protocol import MENU_SUFFIX
from test_outlet_windup import OUT as WIND
from test_restart_flight import qualification,twenty_clean_wins
from test_retention_carries import OUT as STUDY,improved,play

OUT=STUDY/"release-after-contact"
SYSTEM=("You control @. Ease sprint for a brief close dribble through a challenge. Dribble stays on "
        "until released. When the close touch ends, press D to release dribble. Choose one listed key."+MENU_SUFFIX)


if __name__=="__main__":
    source=Path(json.loads((WIND/"direction-decisions/decision.json").read_text())["qualification"])
    OUT.mkdir(exist_ok=True)
    seeds=dict(development=list(range(14895,14915)),confirmation=list(range(14915,14955)))
    cfg=dict(mode="bounded",system=SYSTEM)
    save(OUT/"design.json",dict(source=str(source),seeds=seeds,system=SYSTEM,method="The first pilot "
         "produced 20 real dribble activations and zero releases when requested. The new release cue tracks "
         "the native sticky flag continuously and offers an explicit choice to finish after four ticks or "
         "when control changes. Test the same 21 release decisions before new games. Require actual release "
         "on at least 90%. In matches require native release after at least 90% as many starts plus the "
         "possession, attack and defensive criteria. Compare against the fresh directional passing player."))
    cache=DecisionCache(CACHE,"",(source/"sampler-checkpoint.txt").read_text().strip())
    samples=[]
    try:
        for p in sorted((STUDY/"development/control").glob("match-*.json")):
            g=load_match(p)
            new=dict(g,features=dict(g["features"],protect_carry=cfg))
            for i,row in enumerate(g["decisions"]):
                old=stage(g["decisions"],i,"control")
                if not old or old[0]!="D":
                    continue
                cue=messages(new,i)
                if not cue or "D=" not in cue[1]["content"]:
                    continue
                system,user=cue
                key=cache.choose(user["content"],system["content"])
                samples.append(dict(seed=g["seed"],tick=i,new=key,old=row["reply"]))
    finally:
        cache.db.close()
    released=sum(r["new"]=="D" for r in samples)
    save(OUT/"same-state.json",dict(released=released,samples=samples))
    print("matched release",released,len(samples),flush=True)
    if len(samples)!=21 or released<.9*len(samples):
        save(OUT/"decision.json",dict(stopped="same-state release"))
    else:
        for stage_name,ss in seeds.items():
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs={m:pool.submit(play,stage_name,m,ss,OUT,source,SYSTEM) for m in ("bounded","regular")}
                a,b=jobs["bounded"].result(),jobs["regular"].result()
            passed=(a["actions"]["native_close_dribble"]>0 and
                    a["actions"]["native_release"]>=.9*a["actions"]["native_close_dribble"] and improved(a,b))
            save(OUT/(stage_name+".json"),dict(bounded=a,regular=b,passed=passed))
            print(stage_name,a,b,passed,flush=True)
            if not passed:
                save(OUT/"decision.json",dict(stopped=stage_name))
                break
        else:
            folder,result=qualification(OUT/"confirmation/bounded","medium")
            audit(folder,source,"paired-open-outlet")
            save(OUT/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
            if result["passed"] and twenty_clean_wins(result["scores"]):
                qualification(folder,"hard")
