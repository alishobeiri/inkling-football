"""Teach Inkling to choose between marking routes using observed native outcomes and a local pitch view."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

from branch_marking_assignments import OUT as BRANCH, FLIGHT
from test_marking_assignments import OUT as PROJECT
from test_restart_flight import ROOT, SOURCE, SCENARIO, CACHE, fixtures, config, qualification, twenty_clean_wins
from test_carry_pressure import improved
from evaluate_inkling import DecisionCache
from marking_board import GUIDE, briefing
from match_analysis import score_totals
from match_store import load_match, save
from passing_reward import passing_stats
from player_context import system_prompt
from sampling_protocol import MENU_SUFFIX

OUT=PROJECT/"four-player-context"
MODEL=(SOURCE/"sampler-checkpoint.txt").read_text().strip()


def system(advice):
    return system_prompt(12,SCENARIO,1,GUIDE+("\n"+advice if advice else ""))+MENU_SUFFIX


def settings(view,advice):
    fs=config("meet")
    if view!="original":
        fs["marking_board"]=dict(view=view,system=system(advice))
    return fs


def samples(group,output=OUT):
    while not (BRANCH/f"{group}.json").is_file():
        time.sleep(3)
    sources={"training":[FLIGHT/"development/meet",FLIGHT/"confirmation/meet"],
             "test":[SOURCE.parents[2]/"combined-defense/development/meet"],
             "training-extra":[SOURCE.parents[2]/"onside-and-free-kicks/development/meet",PROJECT/"development/original"],
             "reserved-extra":[PROJECT/"confirmation/original",SOURCE.parents[2]/"contested-regain/development/original"]}[group]
    rows=[]
    skipped=Counter()
    for fp in sorted((BRANCH/group).glob("seed-*.json")):
        d=json.loads(fp.read_text())
        path=next(p/f"match-{d['seed']}.json" for p in sources if (p/f"match-{d['seed']}.json").exists())
        g=load_match(path)
        views={v:dict(g,features=settings(v,"")) for v in ("map","distances")}
        for c in d["records"]:
            cues={v:briefing(pg,c["tick"]) for v,pg in views.items()}
            if not all(cues.values()):
                skipped["no corresponding menu"]+=1
                continue
            keys=cues["map"][1]
            if keys!=cues["distances"][1] or not set(keys)<=set(c["outcomes"]) or c["keys"]["original"] not in keys:
                skipped["menu differs from replayed buttons"]+=1
                continue
            rows.append(dict(seed=d["seed"],tick=c["tick"],map=cues["map"][0],distances=cues["distances"][0],
                             original=c["keys"]["original"],available=keys,outcomes=c["outcomes"]))
    save(output/f"{group}-coverage.json",dict(positions=len(rows),omitted=skipped,seeds=len({r["seed"] for r in rows})))
    return rows


def coaches(rows):
    folder=OUT/"coaching"
    folder.mkdir(exist_ok=True)
    if not (folder/"fable.txt").exists():
        evidence=[]
        for r in rows:
            labels=[(r["outcomes"][k]["ga"],-r["outcomes"][k]["gf"]) for k in r["available"]]
            if len(set(labels))>1:
                evidence.append(dict(pitch=r["map"],outcomes={k:{f:r["outcomes"][k][f] for f in ("gf","ga","box","regain")}
                        for k in r["available"]}))
        evidence=sorted(evidence,key=lambda r:-len({o["ga"] for o in r["outcomes"].values()}))[:16]
        prompt=("Give the small player at most 75 words of tactical instructions to choose one displayed button "
                "at the first opportunity for one outfielder to approach the carrier and another to mark a runner. "
                "The system shows approximate distances to both and may show a four-player map. Incorporate when "
                "to keep doing the usual action, when to cut the supply lane and when to stay goal-side. Every "
                "example changes only one button and then uses the ordinary hosted policy for fourteen seconds. "
                "Avoid inferring universal rules from a single event. The opponent and our team both attack normally. "
                "Return only instructions for this situation. Paired replay data: "+json.dumps(evidence,separators=(",",":")))
        save(folder/"evidence.json",evidence)
        (folder/"request.txt").write_text(prompt+"\n")
        subprocess.run([str(ROOT/".football/bin/python"),"-u",__file__,"--coaches"],cwd=ROOT,check=True)
    return {"neutral":"","astra":(folder/"astra.txt").read_text().strip(),"fable":(folder/"fable.txt").read_text().strip()}


def score_cases(rows,view,advice,checkpoint=MODEL):
    current=Counter()
    cache=DecisionCache(CACHE,system(advice),checkpoint)
    try:
        texts=sorted({r[view] for r in rows})
        with ThreadPoolExecutor(max_workers=6) as pool:
            answers=dict(zip(texts,pool.map(cache.choose,texts)))
        for r in rows:
            key=answers[r[view]]
            assert key in r["available"]
            v=r["outcomes"][key]
            current.update(cases=1,changed=key!=r["original"],ga=v["ga"],gf=v["gf"],box=v["box"],goal_in_attack=v["goal_in_attack"])
    finally:
        cache.db.close()
    return current


def measure(mode,seeds,cfg):
    scores=[]
    passing=Counter()
    for game in fixtures(OUT/"matches"/mode,cfg,seeds):
        scores.append(game["score"])
        passing.update(passing_stats(game))
    return dict(**score_totals(scores),scores=scores,passing=passing)


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    seeds=list(range(10893,10933))
    save(OUT/"design.json",dict(full_match_seeds=seeds,
        method="Teach on 60 completed games, with coach evidence from scored branches only. Compare fixed numeric "
        "and four-player map contexts with both coaches and a neutral instruction on 32 other games. Evaluate "
        "every option on exactly the same supported positions. Keep one candidate that reduces goals against "
        "without losing more than one attacking goal, or ties on goals against and increases goals for. "
        "It must then improve goals against or clean wins on 40 new matched games while meeting the usual scoring gate."))
    train=samples("training")
    advice=coaches(train)
    reserved=samples("test")
    baseline=Counter()
    for r in reserved:
        v=r["outcomes"][r["original"]]
        baseline.update(cases=1,gf=v["gf"],ga=v["ga"],box=v["box"],goal_in_attack=v["goal_in_attack"])
    results={"original":baseline}
    for view in ("distances","map"):
        for coach_name,instruction in advice.items():
            results[view+"-"+coach_name]=score_cases(reserved,view,instruction)
            print(view,coach_name,results[view+"-"+coach_name],flush=True)
    save(OUT/"held-out.json",results)
    eligible=[k for k,r in results.items() if k!="original" and r["changed"] and
              (r["ga"]<baseline["ga"] and r["gf"]>=baseline["gf"]-1 or r["ga"]==baseline["ga"] and r["gf"]>baseline["gf"])]
    if not eligible:
        save(OUT/"decision.json",dict(stopped="held-out native branches"))
        return
    selected=min(eligible,key=lambda k:(results[k]["ga"],-results[k]["gf"],results[k]["box"],k))
    view,who=selected.split("-")
    conf={"original":settings("original",""),selected:settings(view,advice[who])}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={m:pool.submit(measure,m,seeds,f) for m,f in conf.items()}
        full={m:job.result() for m,job in jobs.items()}
    save(OUT/"full.json",full)
    print("matched", {k:[v[n] for n in ("wins","clean_wins","goals_for","goals_against")] for k,v in full.items()},flush=True)
    if not improved(full[selected],full["original"]):
        save(OUT/"decision.json",dict(stopped="full matches",variant=selected))
        return
    src=OUT/"matches"/selected
    subprocess.run([str(ROOT/".football/bin/python"),"verify_evaluation.py",*[str(src/f"match-{s}.json") for s in seeds[::16]],"--cache",str(CACHE)],check=True,cwd=ROOT)
    q,r=qualification(src,"medium")
    if r["passed"] and twenty_clean_wins(r["scores"]):
        qualification(q,"hard")


if __name__=="__main__":
    if "--coaches" in sys.argv:
        from football_loop import coach
        from dotenv import load_dotenv
        load_dotenv(ROOT/".env")
        folder=OUT/"coaching"
        opts=[load_match(FLIGHT/"development/meet"/f"match-{s}.json") for s in (10304,10312,10318)]
        result=coach(opts,folder,(folder/"request.txt").read_text())
        (folder/"fable.txt").write_text(result.strip()+"\n")
    else:
        main()
