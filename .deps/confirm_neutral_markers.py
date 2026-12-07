"""Separate the effect of a terse menu from the effect of adding movements to mark other runners."""
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess

from audit_new_qualifications import audit
from branch_guard_receiver import CACHE,PARENT,PLAYERS,ROOT
from guard_receiver import marking_menu
from match_store import load_match,save
from test_box_and_return import measure
from test_restart_flight import qualification,twenty_clean_wins


if __name__=="__main__":
    prior=PLAYERS/"neutral-menus"
    before=json.loads((prior/"development.json").read_text())
    assert before["neutral"]["clean_wins"]>before["original"]["clean_wins"] and before["neutral"]["goals_for"]>before["original"]["goals_for"]
    system=json.loads((prior/"probe.json").read_text())["system"]
    out=PLAYERS/"terse-marking"
    out.mkdir(exist_ok=True)
    seeds=json.loads((prior/"full-design.json").read_text())["stages"]["confirmation"]
    assert not (prior/"confirmation").exists()
    policies={m:("marking_menu",dict(mode=m,system=system)) for m in ("neutral_usual","neutral_nine","neutral")}
    modes=["original",*policies]
    save(out/"design.json",dict(seeds=seeds,modes=modes,reason="The terse control in development scored eight more goals and had "
         "one more clean win. Freeze that player on the forty already reserved seeds. Compare the usual player, "
         "its ordinary buttons with a terse presentation, extra directions to mark #9 and extra directions to mark "
         "any reachable runner. Promote the wider menu only if it beats standard play on clean wins or concessions, "
         "preserves both goal totals and wins against all controls, and changes a real decision."))
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs={m:pool.submit(measure,out,"confirmation",m,seeds,policies) for m in modes}
        results={m:j.result() for m,j in jobs.items()}
    for m in modes[1:]:
        changed=0
        for seed in seeds:
            base=load_match(out/"confirmation/original"/f"match-{seed}.json")
            alt=load_match(out/"confirmation"/m/f"match-{seed}.json")
            for i,(a,b) in enumerate(zip(base["decisions"],alt["decisions"],strict=True)):
                if a["reply"]!=b["reply"]:
                    assert a["state"]==b["state"] and marking_menu(alt,i)
                    changed+=1
                    break
        results[m]["choices"]["changed_matches"]=changed
    save(out/"confirmation.json",results)
    v,b=results["neutral"],results["original"]
    passed=(v["choices"]["changed_matches"]>0 and (v["clean_wins"]>b["clean_wins"] or v["goals_against"]<b["goals_against"])
            and all(v["goals_against"]<=results[m]["goals_against"] and
                    all(v[k]>=results[m][k] for k in ("goals_for","wins","clean_wins")) for m in modes[:-1]))
    print({m:[r[k] for k in ("wins","clean_wins","goals_for","goals_against")] for m,r in results.items()},passed,flush=True)
    if passed:
        chosen=out/"confirmation/neutral"
        subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*[str(chosen/f"match-{s}.json") for s in seeds[::15]],
                        "--cache",str(CACHE)],cwd=ROOT,check=True)
        fresh,result=qualification(chosen,"medium")
        audit(fresh,PARENT,"paired-switch-only")
        save(out/"decision.json",dict(selected="neutral",qualification=str(fresh)))
        if result["passed"] and twenty_clean_wins(result["scores"]):
            qualification(fresh,"hard")
    else:
        save(out/"decision.json",dict(stopped="confirmation"))
