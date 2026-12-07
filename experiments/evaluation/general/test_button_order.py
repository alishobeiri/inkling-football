"""Rank the displayed buttons using Inkling's own likelihoods with each button in each position."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
from refine_central_break import BASE,CACHE,OUT as REFINED,ROOT,SYSTEM,cases,full
from evaluate_inkling import DecisionCache
from match_store import save
from phase_controls import prompt_keys
from sampling_protocol import MENU_SUFFIX,BALANCED_SUFFIX,menu_orders
from qualify_defensive_trials import qualification,twenty_clean_wins

OUT=REFINED/"balanced-options"

def assess(rows,cp,system):
    cache=DecisionCache(CACHE,system,cp)
    controls=prompt_keys(system);queries={}
    for c in rows:
        orders=menu_orders(c["prompt"],controls)
        assert orders==menu_orders(c["reverse_prompt"],controls)
        queries[c["prompt"]]=orders[0]
    unique=sorted(set(queries.values()))
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            answers=dict(zip(unique,pool.map(cache.choose,unique),strict=True))
    finally:cache.db.close()
    tally=Counter()
    for c in rows:
        k=answers[queries[c["prompt"]]]
        assert k in c["menu"]
        v=c["outcomes"][k]
        tally.update(windows=1,ga=v["ga"],gf=v["gf"],box=v["box_before_regain"],switch=k=="w",
                     agreement_with_original=k==c["model"])
    return dict(tally)


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    rows=cases("held-out");coached=SYSTEM+"\n"+(REFINED/"coaching/fable.txt").read_text().strip()
    variants={"balanced-coach":(BASE,coached+BALANCED_SUFFIX),"balanced-trained":((REFINED/"sampler-checkpoint.txt").read_text().strip(),SYSTEM+BALANCED_SUFFIX)}
    seeds=list(range(10517,10557))
    save(OUT/"design.json",dict(seeds=seeds,assessment="For a given field state ask the same checkpoint for the next-token log probability of every displayed button. Move each option through each position once. Choose the greatest mean log probability. Compare with normal play and the promoted coach in the recorded order on 221 real same-state branches. Require no added concessions, at most one lost goal scored and an improvement in concessions, scoring, or box entries against the coach, before 40 previously unused full fixtures."))
    existing=json.loads((REFINED/"displayed-only/held-out.json").read_text());b=existing["reports"]["fable"]["prompt"];u=existing["usual"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={k:pool.submit(assess,rows,*v) for k,v in variants.items()};reports={k:j.result() for k,j in jobs.items()}
    ok=[k for k,a in reports.items() if a["ga"]<=min(u["ga"],b["ga"]) and a["gf"]>=max(u["gf"],b["gf"])-1 and (a["ga"]<b["ga"] or a["gf"]>b["gf"] or a["box"]<b["box"])]
    save(OUT/"branch-results.json",dict(rows=len(rows),usual=u,coach=b,balanced=reports,eligible=ok));print(reports,ok,flush=True)
    if not ok:return
    winner=min(ok,key=lambda k:(reports[k]["ga"],-reports[k]["gf"],reports[k]["box"]))
    methods={"usual":(BASE,SYSTEM),"fable":(BASE,coached+MENU_SUFFIX),winner:variants[winner]}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={k:pool.submit(full,k,*v,seeds,OUT) for k,v in methods.items()};results={k:j.result() for k,j in jobs.items()}
    save(OUT/"matches.json",results);a=results[winner]
    advance=all(a["goals_against"]<=b["goals_against"] and a["clean_wins"]>=b["clean_wins"] and
        (a["goals_against"]<b["goals_against"] or a["clean_wins"]>b["clean_wins"]) and a["wins"]>=b["wins"]-1 and a["goals_for"]>=.85*b["goals_for"] for b in (results["usual"],results["fable"]))
    save(OUT/"decision.json",dict(winner=winner,advance=advance))
    if advance:
        folder=OUT/"matches"/winner
        subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*[str(folder/f"match-{s}.json") for s in seeds[::17]],"--cache",str(CACHE)],cwd=ROOT,check=True)
        m,r=qualification(folder,"medium")
        if r["passed"] and twenty_clean_wins(r["scores"]):qualification(m,"hard")


if __name__=="__main__":main()
