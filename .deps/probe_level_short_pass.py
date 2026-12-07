"""Replay actual borderline short passes before a protected lead, changing only the initial review and its route."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from math import log
import json,sqlite3,sys
from pathlib import Path
from branch_return_run import collect
from compare_clean_defenses import PRIOR
from compare_dribble_pursuit import ROOT,CACHE
from compare_leading_offsides import OUT as PARENT
from evaluate_inkling import DecisionCache,simulator_slot
from locate_level_pass_losses import observe
from match_store import load_match,save
from pass_review import decide,followup
from phase_controls import keys_for,native_controls,options
from probe_contested_outlet import BASE
from sampling_protocol import policy_id

OUT=PARENT/"level-pass-replays"
def source(stage):
    if stage=="archive":
        folders=[(BASE/k,"guard") for k in ("development","confirmation")]
        folders.extend((BASE.parent/n/"development","usual") for n in ("shorter-risk-window","onside-aim-agreement","onside-aim-through-contact"))
    elif stage=="reserve":
        folders=[(PRIOR,"usual"),(PARENT/"confirmation","usual")]
    else:raise ValueError(stage)
    return [(p,root/"referee"/f"medium-{arm}-{p.name}") for root,arm in folders for p in sorted((root/"medium"/arm).glob("match-*.json"))]

def prepare(stage):
    pairs=source(stage);assert len({p.name for p,_ in pairs})==len(pairs)
    fn=OUT/(stage+"-positions.json")
    if not fn.exists():
        with ProcessPoolExecutor(max_workers=2) as pool:events=[v for group in pool.map(observe,pairs) for v in group]
        save(fn,events)
    return pairs,json.loads(fn.read_text())

def engine(path,stage):
    from football_loop import football,state
    g=load_match(path);rows=g["decisions"];fs=g["features"]
    events={e["tick"]:e for e in json.loads((OUT/(stage+"-positions.json")).read_text()) if e["seed"]==g["seed"]}
    action_set,ids,_=native_controls(*options(fs));keys=keys_for(*options(fs))
    cfg=dict(fs,pass_review=dict(fs["pass_review"],short_cut=log(.10/.90)))
    cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=4096)
    def ask(system,text):
        record=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        if record:return json.loads(record[0])["key"]
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def choose(pair):return ask(pair[0]["content"],pair[1]["content"])
    records=[]
    with simulator_slot():
        env=football.create_environment(env_name=json.loads((path.parent/"settings.json").read_text())["scenario"],representation="raw",
            other_config_options=dict(action_set=action_set,game_engine_random_seed=g["seed"],episode_number=g["seed"]%2,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0];native=env.unwrapped._env._env;assert native.config.offsides
            for i,row in enumerate(rows):
                if i in events:
                    orig=row["state"];snap=env.get_state();assert state(raw,12,fs)==orig
                    outcomes={}
                    for arm in ("usual","review"):
                        env.set_state(snap);s=orig;hist=rows[:i].copy();first=None;kept=0;ours=True;first_key=None;keep_review=True
                        for j in range(i,min(len(rows),i+100)):
                            if arm=="usual":k=rows[j]["reply"]
                            else:
                                hist.append(dict(frame=j,state=s))
                                alternative=dict(g,decisions=hist,features=cfg)
                                continues=(j==i or (keep_review and j<i+16 and followup(alternative,j) is not None))
                                k=decide(alternative if continues else dict(g,decisions=hist,features=fs),j,choose)
                                hist[-1].update(reply=k,action=keys[k])
                            if j==i:first_key=k
                            action=ids[keys[k]];prior=env.get_state() if ours else None
                            z=state(env.step(action)[0][0],12,fs)
                            if arm=="usual":assert z==(rows[j+1]["state"] if j+1<len(rows) else g["final_state"])
                            side,shirt=z["possession"]
                            if z["mode"]!="normal" or z["score"]!=orig["score"]:
                                if first is None and z["mode"]=="free_kick" and prior is not None:
                                    env.set_state(prior);native.config.offsides=False
                                    try:whistle=int(env.step(action)[0][0]["game_mode"])==0
                                    finally:native.config.offsides=True;env.set_state(prior)
                                    assert state(env.step(action)[0][0],12,fs)==z
                                    if whistle:first="offside"
                                if first is None:first="stoppage"
                                ours=False
                            elif side==1:
                                if first is None:first="intercepted"
                                ours=False
                            elif side==0 and shirt!=orig["active"] and first is None:first="completed"
                            if first is not None:keep_review=False
                            if ours and side==0:kept+=1
                            s=z
                            if s["score"]!=orig["score"]:break
                        outcomes[arm]=dict(first=first or "unsolved",key=first_key,retained=kept,gf=s["score"][0]-orig["score"][0],ga=s["score"][1]-orig["score"][1])
                    records.append(dict(event=events[i],outcomes=outcomes));env.set_state(snap)
                raw=env.step(ids[row["action"]])[0][0]
            assert state(raw,12,fs)==g["final_state"]
        finally:env.close();db.close()
    save(OUT/stage/path.name.replace("match-","seed-"),dict(records=records))

def totals(rs,arm):
    c=Counter(positions=len(rs))
    for r in rs:
        o=r["outcomes"][arm]
        c[o["first"]]+=1;c.update(retained=o["retained"],gf=o["gf"],ga=o["ga"],changed=o["key"]!=r["outcomes"]["usual"]["key"])
    return c

def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    design=dict(archive=[p.name for p,_ in source("archive")],reserve=[p.name for p,_ in source("reserve")],
        method="At ordinary previously selected short passes just below the offside trigger and before any protected lead, restore the exact game state, let Inkling choose after the sensitive short-pass warning, and finish the original supporting route for up to 1.6 seconds. Continue the original hosted player for up to 10 seconds or the next goal. Include successful original passes. Select one field region on the archive with at least eight situations, fewer actual offside calls, equal or more completed first receptions and controlled ticks, no fewer goals scored or more conceded. Apply unchanged on reserve. Only advance a replicated region to full medium games.")
    assert not (set(design["archive"])&set(design["reserve"]))
    save(OUT/"design.json",design)
    pairs,events=prepare(stage);seeds={e["seed"] for e in events}
    paths=[p for p,_ in pairs if int(p.stem.split("-")[1]) in seeds]
    cache=DecisionCache(CACHE,"",(paths[0].parent/"sampler-checkpoint.txt").read_text().strip())
    try:records=collect(paths,stage,cache,OUT,__file__)
    finally:cache.db.close()
    assert len(records)==len(events)
    zones=("own","midfield","final_third","outside_final_third","all") if stage=="archive" else (json.loads((OUT/"archive.json").read_text())["selected"],)
    report={};eligible=[]
    for zone in zones:
        if zone is None:continue
        rs=[r for r in records if zone=="all" or r["event"]["zone"]==zone or (zone=="outside_final_third" and r["event"]["zone"]!="final_third")]
        a,b=(totals(rs,m) for m in ("usual","review"))
        report[zone]=dict(usual=a,review=b)
        if len(rs)>=8 and b["offside"]<a["offside"] and all(b[k]>=a[k] for k in ("completed","retained","gf")) and b["ga"]<=a["ga"]:
            eligible.append((a["offside"]-b["offside"],b["completed"]-a["completed"],zone))
    selected=max(eligible)[-1] if eligible else None
    save(OUT/(stage+".json"),dict(report=report,selected=selected,fixtures=len(pairs)))
    print(stage,selected,report,flush=True)
if __name__=="__main__":
    if sys.argv[1]=="--engine":engine(Path(sys.argv[2]),sys.argv[3])
    else:run(sys.argv[1])
