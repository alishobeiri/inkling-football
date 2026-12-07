"""Separate the effect of pressing after a switch from the four later passing instructions."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import shutil
import sys

from compare_dribble_pursuit import ROOT, eligible, play
from compare_hard_archives import ARMS, OUT as ARCHIVE, SEEDS, first_changes
from match_store import load_match, save
from qualify_inkling import file_hash
from switch_followup import transferred

OUT = ROOT/"runs/hard-development/switch-pressure-passing"
EXTRAS = {"circulation","possession_followup","onside_passing","outlet_windup"}
CONFIRM = {"hard":list(range(15485,15525)), "medium":list(range(15485,15505))}


def prepare():
    OUT.mkdir(exist_ok=True)
    older, current = (json.loads((ARMS[k]/"features.json").read_text()) for k in ("pressure","usual"))
    core = dict(older)
    assert core.pop("switch_followup")=="pressure"
    assert set(current)-set(core)==EXTRAS and all(current[k]==v for k,v in core.items())
    for f in ("tactics.txt","sampler-checkpoint.txt"):
        assert file_hash(ARMS["pressure"]/f)==file_hash(ARMS["usual"]/f)
    sources = {}
    for name,features in (("core",core),("passing_pressure",dict(current,switch_followup="pressure"))):
        d=OUT/"players"/name
        d.mkdir(exist_ok=True,parents=True)
        for f in ("tactics.txt","sampler-checkpoint.txt"):
            if (d/f).exists(): assert file_hash(d/f)==file_hash(ARMS["usual"]/f)
            else: shutil.copyfile(ARMS["usual"]/f,d/f)
        if (d/"features.json").exists(): assert features==json.loads((d/"features.json").read_text())
        else: save(d/"features.json",features)
        sources[name]=d
    config=dict(stages=dict(development=SEEDS["development"],confirmation=CONFIRM),
                players={k:file_hash(v/"features.json") for k,v in {**sources,**{k:ARMS[k] for k in ("pressure","usual")}}.items()},
                method="Complete the two-by-two comparison of the original attacking context and the later passing additions, each with and without a single press immediately after a successful switch. Verify the first distinct action within each pair is pressure after an identical switch. On development and fresh confirmation require the usual hard and medium match gate and a strict improvement in clean wins or goals against on hard.")
    design=OUT/"design.json"
    if design.exists():assert config==json.loads(design.read_text())
    else:save(design,config)
    return sources


def run(stage):
    sources=prepare()
    if stage=="design":return
    seeds=SEEDS["development"] if stage=="development" else CONFIRM
    modes=list(sources) if stage=="development" else ["usual",json.loads((OUT/"development.json").read_text())["selected"]]
    assert all(modes)
    profiles={**ARMS,**sources}
    results={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={pool.submit(play,OUT/stage/level/mode,level,"usual",fixtures,"pressure_factorial",None,None,None,profiles[mode]):(level,mode)
              for level,fixtures in seeds.items() for mode in modes}
        for job in as_completed(jobs):
            level,mode=jobs[job]
            r=results.setdefault(mode,{})[level]=job.result()
            print(level,mode,[r[k] for k in ("wins","clean_wins","goals_for","goals_against")],flush=True)
    mechanism={}
    groups=[("core","pressure"),("usual","passing_pressure")] if stage=="development" else []
    for level,fixtures in seeds.items():
        folders={m:OUT/stage/level/m for m in modes}
        if stage=="development":
            for m in ("usual","pressure"):
                folders[m]=ARCHIVE/stage/level/m
                results.setdefault(m,{})[level]=json.loads((folders[m]/"summary.json").read_text())
        for a,b in groups:
            aligned = first_changes(folders[a],folders[b],fixtures)
            recoveries={a:0,b:0}
            for e in aligned:
                i=e["tick"]
                for m in (a,b):
                    g=load_match(folders[m]/f"match-{e['seed']}.json")
                    assert transferred(g["decisions"],i)
                    if m==b: assert g["decisions"][i]["reply"]=="c"
                    for r in g["decisions"][i+1:i+51]:
                        z=r["state"]
                        if z["mode"]!="normal" or z["score"]!=g["decisions"][i]["state"]["score"]: break
                        if z["possession"][0]==0:
                            recoveries[m]+=1
                            break
            mechanism[level+"-"+b]=dict(changed_games=len(aligned),regained_in_5s=recoveries,records=aligned)
        for m in (("core","passing_pressure") if stage=="development" else modes[1:]):
            changes=first_changes(folders["usual"],folders[m],fixtures)
            results[m][level]["choices"]=dict(changed=len(changes))
    winners=[m for m in modes if m!="usual" and eligible(results[m],results["usual"])
             and (results[m]["hard"]["clean_wins"]>results["usual"]["hard"]["clean_wins"] or
                  results[m]["hard"]["goals_against"]<results["usual"]["hard"]["goals_against"])]
    selected=max(winners,key=lambda m:(results[m]["hard"]["clean_wins"],-results[m]["hard"]["goals_against"]),default=None)
    save(OUT/(stage+".json"),dict(results=results,mechanism=mechanism,selected=selected))
    print("selected",selected,flush=True)


if __name__=="__main__":
    run(sys.argv[1])
