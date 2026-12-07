"""Check whether a neutral field description helps Inkling break close action rankings."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from audit_new_qualifications import audit
from branch_runner_or_carrier import CACHE, PARENT
from evaluate_inkling import DecisionCache
from fit_recovery_sequence import OUT as TRAINED, REFERENCE
from match_analysis import score_totals
from match_store import save
from recovery_read import SYSTEM, close_choice, messages
from test_archived_tactics_together import acceptable
from test_central_regain import BASE
from test_recovery_sequence import SYSTEM as RANKED
from test_restart_flight import fixtures, qualification, twenty_clean_wins

OUT=TRAINED/"field-choice"


def features(mode):
    fs=json.loads((BASE/"features.json").read_text())
    estimate=json.loads((TRAINED/"validation.json").read_text())
    cfg={k:estimate[k] for k in ("path","sha256")}
    fs["recovery_sequence"]=dict(**cfg,system=RANKED)
    if mode=="field":
        fs["recovery_read"]=dict(**cfg,system=SYSTEM,margin=.8)
    return fs


def compare_labels():
    fs=features("field")
    cases=[]
    for p in sorted((REFERENCE/"sequences/confirmation").glob("seed-*.json")):
        g=json.loads(p.read_text())
        for r in g["records"]:
            start=len(r["prior"])
            rows=r["prior"]+r["moves"]
            for i in range(start,len(rows)):
                c=close_choice(rows,i,start,fs)
                if c is not None:
                    cases.append(dict(seed=g["seed"],tick=r["tick"]+i-start,text=c[0],
                                      rank=c[1][0],pair=c[1],teacher=rows[i]["reply"]))
                    break
    cache=DecisionCache(CACHE,SYSTEM,(PARENT/"sampler-checkpoint.txt").read_text().strip())
    try:
        texts=sorted({x["text"] for x in cases})
        with ThreadPoolExecutor(max_workers=6) as pool:
            answers=dict(zip(texts,pool.map(cache.choose,texts)))
    finally:
        cache.db.close()
    counts=Counter()
    for x in cases:
        k=answers[x["text"]]
        assert k in x["pair"]
        counts.update(cases=1,rank_correct=x["rank"]==x["teacher"],field_correct=k==x["teacher"],
                      changed=k!=x["rank"],either=x["teacher"] in x["pair"])
        x["inkling"]=k
    result=dict(counts=counts,unique_contexts=len(texts),samples=cases)
    save(OUT/"choice-audit.json",result)
    return counts


def play(stage,mode,seeds):
    fs=features(mode)
    scores=[]
    changed=shown=0
    for g in fixtures(OUT/stage/mode,fs,seeds):
        scores.append(g["score"])
        if mode=="field":
            for i,r in enumerate(g["decisions"]):
                if messages(g,i):
                    from recovery_sequence import start_of_recovery
                    q,pair=close_choice(g["decisions"],i,start_of_recovery(g["decisions"],i),fs)
                    assert r["reply"] in pair
                    shown+=1
                    changed+=r["reply"]!=pair[0]
    return dict(**score_totals(scores),shown=shown,changed=changed)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    stages=dict(development=list(range(13935,13955)),confirmation=list(range(13955,13995)))
    save(OUT/"design.json",dict(seeds=stages,system=SYSTEM,method="On the first uncertain choice (margin "
         "at most 0.8) per held-out recovery, hide the suggested order, show local pressure and heading "
         "or the next ball position. Average the hosted model's token scores over both button orders. "
         "Compare the reply to the offline teacher. Advance only if more choices agree with the teacher "
         "and the model sometimes overrides the ranking. Compare full matches against the ranked version "
         "and the original on the same seeds, with no regression in wins, clean wins or conceded goals, "
         "90 percent scoring floor, and a strict gain in clean wins or concessions."))
    c=compare_labels()
    print("observed",c,flush=True)
    if c["field_correct"]<=c["rank_correct"] or not c["changed"]:
        save(OUT/"decision.json",dict(stopped="offline action choice"))
    else:
        for stage,seeds in stages.items():
            with ThreadPoolExecutor(max_workers=3) as pool:
                jobs={m:pool.submit(play,stage,m,seeds) for m in ("field","ranked")}
                regular=pool.submit(lambda: score_totals([g["score"] for g in fixtures(OUT/stage/"regular",
                                     json.loads((BASE/"features.json").read_text()),seeds)]))
                a,b,orig=jobs["field"].result(),jobs["ranked"].result(),regular.result()
            passed=a["changed"]>0 and acceptable(a,b) and acceptable(a,orig)
            save(OUT/(stage+".json"),dict(field=a,ranked=b,regular=orig,passed=passed))
            if not passed:
                save(OUT/"decision.json",dict(stopped=stage))
                break
        else:
            folder,result=qualification(OUT/"confirmation/field","medium")
            audit(folder,BASE,"paired-original-receiver")
            save(OUT/"decision.json",dict(qualification=str(folder),passed=result["passed"]))
            if result["passed"] and twenty_clean_wins(result["scores"]):
                qualification(folder,"hard")
