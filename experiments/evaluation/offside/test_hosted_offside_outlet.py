"""Let Inkling choose every input on paired offside-prone medium attacks."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import fcntl
import json
import shutil
import sys

from audit_short_pass_aim import observer
from branch_return_run import collect
from calibrate_native_pass_targets import OUT as CALIBRATION
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE, ROOT
import compare_space_before_pass as replay
from evaluate_inkling import DecisionCache
from finish_ground_outlet_matches import setup, state_hash
from match_store import load_match, save
from pass_outlet_offside import SYSTEM
from probe_offside_outlet_reroute import OUT as PROBE
from test_hosted_restart_switch import player as parent

OUT=PROBE/"hosted-read"
MODES=("usual","risk","upside")
SEEDS={"development":list(range(18665,18685)),"confirmation":list(range(18685,18705))}


@lru_cache(maxsize=4)
def player(mode):
    if mode in ("usual","official"):
        return parent(mode)
    base=parent("usual")
    dest=OUT/"players"/mode
    dest.mkdir(parents=True,exist_ok=True)
    model=CALIBRATION/"target-estimator.npz"
    cfg=dict(path=str(model.relative_to(ROOT)),sha256=sha256(model.read_bytes()).hexdigest(),
             threshold=json.loads((PROBE/"source.json").read_text())["cut"],variant=mode)
    fs=json.loads((base/"features.json").read_text())
    fs["passing_target_comparison"].update(pass_outlet=cfg,pass_outlet_system=SYSTEM)
    frozen_json(dest/"features.json",fs)
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        if not (dest/name).exists():
            shutil.copyfile(base/name,dest/name)
        assert (dest/name).read_bytes()==(base/name).read_bytes()
    return dest


@lru_cache
def cases(group):
    return {c["seed"]:c for c in json.loads((PROBE/(group+".json")).read_text())["cases"]}


def observe(job):
    from tempfile import TemporaryDirectory
    group,path=job
    c,=json.loads((OUT/group/path.name.replace("match-","seed-")).read_text())["records"]
    api=observer()
    from football_loop import state
    game=load_match(path)
    tick=c["tick"];prior=cases(group)[c["seed"]];start=game["decisions"][tick]["state"]
    result={}
    with TemporaryDirectory() as folder,replay.simulator_slot():
        trace=Path(folder)/"events"
        env,keys,ids=setup(game,path)
        try:
            raw=env.reset()[0]
            for r in game["decisions"][:tick]:
                raw=env.step(ids[r["action"]])[0][0]
            assert state(raw,game["view"],game["features"])==start
            snap=env.get_state()
            for mode,arm in c["arms"].items():
                env.set_state(snap)
                assert api.football_audit_open(bytes(trace))==0
                for j,key in enumerate(arm["buttons"]):
                    api.football_audit_step(j)
                    raw=env.step(ids[keys[key]])[0][0]
                    if str(j+1) in arm["checks"]:
                        assert state_hash(state(raw,game["view"],game["features"]))==arm["checks"][str(j+1)]
                api.football_audit_open(None)
                whistles=[];kicks=[]
                for line in trace.read_text().splitlines():
                    if line.startswith("W "):
                        t,_,side,*_=map(int,line.split()[1:])
                        if side==0 and t<=50: whistles.append(t)
                    if line.startswith("T "):
                        t,_,side,shirt,action,kind=map(int,line.split()[1:])
                        if t<20 and side==0 and shirt==start["active"] and kind==0 and action in (4,5,6):
                            kicks.append([t,action])
                first=arm["next_owner"]
                result[mode]=dict(offsides=bool(whistles),whistles=whistles,teammate=bool(first and first[1]==0),
                    named=bool(first and first[1:]==[0,prior["outlet"]]),opponent=bool(first and first[1]==1),
                    goals=arm["goals"],turned=arm["buttons"][0]==prior["aim"],short=bool(kicks and kicks[0][1]==4),
                    kicks=kicks,first=first)
                if mode=="usual":
                    old=prior["arms"]["usual"]
                    assert (bool(whistles),arm["goals"],first)==(old["offside_5s"],old["goals"],old["first"])
        finally:
            api.football_audit_open(None)
            env.close()
    return dict(seed=c["seed"],tick=tick,arms=result)


def main():
    from dotenv import load_dotenv
    for mode in MODES:player(mode)
    sources=json.loads((PROBE/"design.json").read_text())["sources"]
    groups={g:[Path(p) for p in paths if int(Path(p).stem[6:]) in cases(g)] for g,paths in sources.items()}
    assert [len(ps) for ps in groups.values()]==[35,18]
    frozen_json(OUT/"design.json",dict(sources={g:list(map(str,ps)) for g,ps in groups.items()},modes=list(MODES),seeds=SEEDS,
        method="Same prospectively selected positions as the native mechanics study. Each prompt offers a risky original pass "
        "or a turn toward an onside outlet. One prompt also shows both receivers' forward progress, distance to goal, lane, "
        "and space. All subsequent buttons including wind-up are chosen by hosted Inkling. Replay eighty ticks per branch, "
        "audit native whistles within five seconds, first ownership, physical kicks and goals. Prefer fewer whistles with "
        "no extra concessions and no loss of teammate first possessions in replication. Break ties by goals scored and "
        "completions. Run fresh full matches if scoring also holds across both groups pooled."))
    load_dotenv(ROOT/".env")
    cache=DecisionCache(CACHE,"",(player("usual")/"sampler-checkpoint.txt").read_text().strip())
    reports={}
    try:
        for group,paths in groups.items():
            collect(paths,group,cache,OUT,__file__)
            records=list_native(group,paths)
            stats={m:Counter() for m in MODES}
            for c in records:
                for m,a in c["arms"].items():
                    stats[m].update(n=1,offsides=a["offsides"],teammate=a["teammate"],opponent=a["opponent"],
                                    named=a["named"],turned=a["turned"],short=a["short"],gf=a["goals"][0],ga=a["goals"][1])
            save(OUT/(group+".json"),dict(stats=stats,cases=records))
            print(group,stats,flush=True)
            reports[group]=stats
    finally:
        cache.db.close()
    def total(m,k):return sum(r[m][k] for r in reports.values())
    hold=reports["independent"];usual=hold["usual"]
    eligible=[m for m in MODES[1:] if hold[m]["offsides"]<usual["offsides"] and hold[m]["teammate"]>=usual["teammate"]
              and hold[m]["ga"]<=usual["ga"] and total(m,"ga")<=total("usual","ga") and total(m,"gf")>=total("usual","gf")]
    chosen=min(eligible,key=lambda m:(hold[m]["offsides"],-total(m,"gf"),-total(m,"teammate")),default=None)
    save(OUT/"decision.json",dict(selected=chosen))
    if chosen:
        from compare_regain_first_headings import run
        from compare_numeric_pass_roles import qualifies
        for group in SEEDS:
            run(group,("usual",chosen,"official"),OUT,SEEDS,player)
            report=json.loads((OUT/(group+".json")).read_text());sc=report["scores"]
            if not report["changes"][chosen] or not all(qualifies(sc[chosen],sc[b]) for b in ("usual","official")):return
        from qualify_defensive_trials import qualification
        from qualify_inkling import twenty_clean_wins
        path,score=qualification(OUT/"confirmation"/chosen,"medium")
        save(OUT/"qualification.json",dict(path=str(path),result=score))
        if score["passed"] and twenty_clean_wins(score["scores"]):
            path,score=qualification(path,"hard")
            save(OUT/"hard-qualification.json",dict(path=str(path),result=score))


def list_native(group,paths):
    import subprocess
    subprocess.run([str(ROOT/".football/bin/python"),__file__,"--observe",group],check=True)
    records=json.loads((OUT/(group+"-native.json")).read_text())
    assert len(records)==len(paths)
    return records


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        group=sys.argv[3];replay.HORIZON=80
        path=Path(sys.argv[2])
        with path.open("rb") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (OUT/group/path.name.replace("match-","seed-")).is_file():
                replay.engine(path,group,sample_event=lambda rows,seed:cases(group)[seed]["tick"],
                              output=OUT,modes=MODES,policy=player,phase_tag="pass_outlet",receipt_metrics=True)
    elif sys.argv[1:2]==["--fixtures"]:
        from dotenv import load_dotenv
        load_dotenv(ROOT/".env")
        group=sys.argv[2]
        paths=[Path(p) for p in json.loads((OUT/"design.json").read_text())["sources"][group]]
        cache=DecisionCache(CACHE,"",(player("usual")/"sampler-checkpoint.txt").read_text().strip())
        try:
            collect(paths,group,cache,OUT,__file__)
        finally:
            cache.db.close()
    elif sys.argv[1:2]==["--observe"]:
        group=sys.argv[2];paths=json.loads((OUT/"design.json").read_text())["sources"][group]
        with ProcessPoolExecutor(max_workers=3) as pool:
            records=list(pool.map(observe,[(group,Path(p)) for p in paths]))
        save(OUT/(group+"-native.json"),records)
    else:
        main()
