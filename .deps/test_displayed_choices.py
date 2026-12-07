"""Give each coached decoder the same real options on held-out central breaks and in full games."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from refine_central_break import BASE,CACHE,OUT as REFINED,ROOT,SYSTEM,cases,evaluate,full
from match_store import save
from qualify_defensive_trials import qualification,twenty_clean_wins
from sampling_protocol import MENU_SUFFIX

OUT=REFINED/"displayed-only"
def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    existing=json.loads((REFINED/"held-out.json").read_text());rows=cases("held-out")
    original=existing["candidates"]["original"];usual=existing["usual"]
    models={k:SYSTEM+"\n"+(REFINED/"coaching"/f"{k}.txt").read_text().strip()+MENU_SUFFIX for k in ("astra","fable")}
    seeds=list(range(10261,10301))
    save(OUT/"design.json",dict(seeds=seeds,method="Keep the exact model-visible coach prompt. Mask greedy decoding to the keys actually printed for that decision and use the highest-scoring admissible native action. Require both menu orders to match or beat the original context and the usual policy on concessions, within one attacking goal of both, with improvement on concessions or box entries. Select the stronger coach before evaluating 40 unused seeds."))
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={k:pool.submit(evaluate,rows,BASE,s) for k,s in models.items()};results={k:j.result() for k,j in jobs.items()}
    keep=[]
    for k,data in results.items():
        assert not any(v["outside"] for v in data.values())
        if all(v["ga"]<=min(usual["ga"],original[f]["ga"]) and v["gf"]>=max(usual["gf"],original[f]["gf"])-1 for f,v in data.items()) and any(v["box"]<original[f]["box"] or v["ga"]<original[f]["ga"] for f,v in data.items()):
            keep.append(k)
    save(OUT/"held-out.json",dict(eligible=keep,usual=usual,reports=results));print("held-out",results,keep,flush=True)
    if not keep:return
    selected=min(keep,key=lambda k:(sum(v["ga"] for v in results[k].values()),sum(v["box"] for v in results[k].values()),-sum(v["gf"] for v in results[k].values())))
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={k:pool.submit(full,k,BASE,models.get(k,SYSTEM),seeds,OUT) for k in ("usual",selected)}
        reports={k:j.result() for k,j in jobs.items()}
    save(OUT/"full.json",reports);a,b=reports[selected],reports["usual"]
    advance=a["clean_wins"]>=b["clean_wins"] and a["goals_against"]<=b["goals_against"] and (a["clean_wins"]>b["clean_wins"] or a["goals_against"]<b["goals_against"]) and a["wins"]>=b["wins"]-1 and a["goals_for"]>=.85*b["goals_for"]
    save(OUT/"decision.json",dict(coach=selected,advance=advance))
    if advance:
        source=OUT/"matches"/selected
        subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*[str(source/f"match-{s}.json") for s in seeds[::15]],"--cache",str(CACHE)],cwd=ROOT,check=True)
        medium,r=qualification(source,"medium")
        if r["passed"] and twenty_clean_wins(r["scores"]):qualification(medium,"hard")


if __name__=="__main__":main()
