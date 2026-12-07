"""Run and score repeatable, seed-paired evaluations of a single-player Hard football policy."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import secrets
import shutil
import subprocess
from tempfile import NamedTemporaryFile

from hard_eval_metrics import comparison, reliability, tactical_counts, tactics_summary
from match_store import digest, load_match, save
from player_context import system_prompt

ROOT = Path(__file__).resolve().parent
RUNS = ROOT/"runs"
TRIALS = RUNS/"hard-evals"
CACHE = RUNS/"reliability/v03/hosted-actions.sqlite"
FILES = ("tactics.txt","features.json","sampler-checkpoint.txt")
HARD = "11_vs_11_hard_stochastic"
ARMS = ("current","challenger")
# The public development fixtures include both kickoff sides. Only this set is reused.
DEVELOPMENT = [
    [96806733,172116938,212212059,266530282,345136362,447798272,465411965,818018037,837743892,966301424,
     1010744771,1133618103,1233133352,1281110142,1411647705,1454911045,1724212606,1754334499,1784700944,1795195449],
    [105045155,174902497,336318237,403458674,437838956,459157933,541285693,582824434,710045615,836279103,
     839488833,987165171,1001490713,1015445580,1147418872,1162468416,1654409320,1707644494,1709362346,1863897018],
]


def read(path):
    return json.loads(path.read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def signature(path):
    return sha256(path.read_bytes()).hexdigest()


def identity(folder):
    return {name:signature(folder/name) for name in FILES}


def put_profile(source, dest):
    dest.mkdir(exist_ok=True,parents=True)
    for name in FILES:
        if (dest/name).exists():
            check(signature(source/name)==signature(dest/name), f"Frozen player differs in {dest/name}")
        else:
            with NamedTemporaryFile(dir=dest,delete=False) as tmp:
                staged=Path(tmp.name)
                try:
                    with (source/name).open("rb") as f:
                        shutil.copyfileobj(f,tmp)
                    tmp.close()
                    staged.replace(dest/name)
                finally:
                    staged.unlink(missing_ok=True)


def check_design(plan, phases):
    used=set()
    for phase in phases:
        blocks=plan[phase]
        check(len(blocks)==2 and all(len(b)==20 for b in blocks), f"Expected two twenties in {phase}")
        flat=[s for block in blocks for s in block]
        check(all(type(s) is int and 0<=s<2**31 for s in flat), "Invalid native seed")
        check(len(set(flat))==40 and not used.intersection(flat), "Fixture sets overlap")
        used.update(flat)


@contextmanager
def locked(path):
    with path.open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        yield


def reserve(trial):
    with locked(TRIALS/".fixtures.lock"):
        if (trial/"design.json").exists():
            return read(trial/"design.json")
        used={s for b in DEVELOPMENT for s in b}
        # Reserve a separate numerical range for prospective suite fixtures. Also check legacy runs.
        for glob in ("match-*.json","progress-*.json"):
            used.update(int(p.stem.split("-")[-1]) for p in RUNS.rglob(glob) if p.stem.split("-")[-1].isdigit())
        for p in TRIALS.glob("*/design.json"):
            plan=read(p)
            used.update(s for k in ("confirmation","reliability") for b in plan.get(k, []) for s in b)
        def block():
            result=[]
            while len(result)<20:
                s=2_000_000_000+secrets.randbelow(100_000_000)
                if s not in used and s%2==len(result)%2:
                    result.append(s)
                    used.add(s)
            return sorted(result)
        plan=dict(version=1,screen=DEVELOPMENT,confirmation=[block(),block()],reliability=[block(),block()],
                  profiles={a:identity(trial/"players"/a) for a in ARMS},
                  eval_code={f:signature(ROOT/f) for f in ("hard_evals.py","hard_eval_metrics.py","verify_evaluation.py",
                            "evaluate_inkling.py","passing_reward.py","crossing_play.py","own_half_possessions.py")})
        check_design(plan,("screen","confirmation","reliability"))
        save(trial/"design.json",plan)
        return plan


@lru_cache(maxsize=32)
def folder_info(folder):
    cfg=read(folder/"settings.json")
    check(cfg["scenario"]==HARD and cfg["interval"]==1 and cfg["view"]==12, f"Expected full Hard at every tick in {folder}")
    check(cfg["features"]==read(folder/"features.json") and
          cfg.get("sampler_checkpoint")== (folder/"sampler-checkpoint.txt").read_text().strip() and
          cfg["sampler_checkpoint"].startswith("tinker://"), f"Policy and hosted settings disagree in {folder}")
    prompt=system_prompt(12,HARD,1,(folder/"tactics.txt").read_text().strip())
    check(digest(prompt)==cfg["system_sha256"],f"Tactics or system prompt mismatch in {folder}")
    proof=read(folder/"verified-decisions.json")
    index={r["seed"]:r for r in proof}
    check(len(index)==len(proof),f"Duplicate native proof in {folder}")
    return cfg,index,identity(folder),signature(folder/"settings.json")


def verified_game(folder, seed):
    cfg,proof,_,settings_hash=folder_info(folder)
    path=folder/f"match-{seed}.json"
    rec=proof[seed]
    game=load_match(path)
    check(game["seed"]==seed and game["finished"] and game["view"]==12 and
          game["score"]==game["final_state"]["score"]==rec["score"] and
          game["frames"]==rec["frames"]==rec["verified_decisions"]==len(game["decisions"])==3001 and
          game["features"]==cfg["features"] and digest(game["system_prompt"])==cfg["system_sha256"],
          f"Match and full native proof disagree for {path}")
    check(all(r["frame"]==i for i,r in enumerate(game["decisions"])), f"Missing simulation ticks in {path}")
    if "trace_sha256" in rec:
        check(rec["trace_sha256"]==signature(path) and rec["settings_sha256"]==settings_hash, f"Stale native proof for {path}")
    return game


def first_difference(a,b):
    for t,(u,v) in enumerate(zip(a["decisions"],b["decisions"],strict=True)):
        check(u["state"]==v["state"], f"Unmatched native state before first changed action in seed {a['seed']}, tick {t}")
        if u["action"]!=v["action"]:
            return t
    check(a["final_state"]==b["final_state"],"Identical controls produced different final states")
    return None


def score_phase(trial,reference,phase,blocks,expected=None):
    pairs=[]
    tactics={a:Counter() for a in ARMS}
    identities={}
    for index,seeds in enumerate(blocks,1):
        folders=dict(current=reference/f"{phase}-{index}/current",challenger=trial/f"{phase}-{index}/challenger")
        for arm,f in folders.items():
            _,proof,files,settings=folder_info(f)
            check(set(seeds)<=proof.keys(), f"Native proofs missing in {f}")
            stamp=dict(files=files,settings=settings)
            check(identities.setdefault(arm,stamp)==stamp, f"{arm} changed between blocks")
            if expected:
                check(files==expected[arm], f"{arm} differs from the frozen player")
        for seed in seeds:
            g={a:verified_game(folders[a],seed) for a in ARMS}
            for a in ARMS:
                tactics[a].update(tactical_counts(g[a]))
            pairs.append(dict(seed=seed,current=g["current"]["score"],challenger=g["challenger"]["score"],
                              first_changed_frame=first_difference(g["current"],g["challenger"]),
                              traces={a:str(folders[a]/f"match-{seed}.json") for a in ARMS}))
    return dict(**comparison(pairs),identities=identities,tactical_rates={a:tactics_summary(c) for a,c in tactics.items()},
                tactical_counts=tactics,pairs=pairs)


def play_block(profile, dest, seeds, cache):
    put_profile(profile,dest)
    native=ROOT/".football/bin/python"
    proof_path=dest/"verified-decisions.json"
    old=read(proof_path) if proof_path.exists() else []
    # Reenter the normal match launcher even on resume. It checks the live runtime
    # fingerprint and reuses finished matches without requesting new decisions.
    cmd=[str(ROOT/".training/bin/python"),str(ROOT/"evaluate_inkling.py"),str(dest),"--view","12","--interval","1",
         "--difficulty","hard","--diagnostic","--cache",str(cache),"--checkpoint",str(dest/"sampler-checkpoint.txt"),
         "--seeds",*map(str,seeds)]
    with (dest/"evaluation.log").open("a") as log:
        subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=log,check=True)
    settings_hash=signature(dest/"settings.json")
    verified={r["seed"]:r for r in old}
    pending=[]
    for seed in seeds:
        path=dest/f"match-{seed}.json"
        r=verified.get(seed,{})
        if r.get("trace_sha256")!=signature(path) or r.get("settings_sha256")!=settings_hash:
            pending.append(path)
    if pending:
        process=subprocess.run([str(native),str(ROOT/"verify_evaluation.py"),*map(str,pending),"--cache",str(cache)],
                               cwd=ROOT,capture_output=True,text=True)
        if process.returncode:
            raise RuntimeError(f"Native verification failed in {dest}\n{process.stderr[-1500:]}")
        records=[json.loads(line) for line in process.stdout.splitlines() if line.startswith('{"seed"')]
        check([r["seed"] for r in records]==[int(p.stem[6:]) for p in pending],"Missing native replay results")
        for r,path in zip(records,pending,strict=True):
            check(r["frames"]==r["verified_decisions"]==3001,"Incomplete native trace")
            verified[r["seed"]]=dict(r,trace_sha256=signature(path),settings_sha256=settings_hash)
        save(proof_path,[verified[s] for s in sorted(verified)])


def score_reliability(trial,plan,expected):
    check_design(plan,("screen","confirmation","reliability"))
    result=[]
    for i,seeds in enumerate(plan["reliability"],1):
        folder=trial/f"reliability-{i}"/"challenger"
        _,_,files,settings=folder_info(folder)
        check(dict(files=files,settings=settings)==expected,"Reliability player differs from the confirmed player")
        result.append([dict(seed=s,score=verified_game(folder,s)["score"]) for s in seeds])
    return reliability(result)


def verdict(stages):
    if not stages["screen"]["passed"]:
        return "keep incumbent after development"
    if "confirmation" not in stages:
        return "await fresh paired confirmation"
    if not stages["confirmation"]["passed"]:
        return "keep incumbent after confirmation"
    return "qualified improvement"


def archived(trial,reference):
    plan=read(trial/"design.json")
    check_design(plan,("screen","confirmation"))
    stages={}
    for phase in ("screen","confirmation"):
        if phase=="confirmation" and not stages["screen"]["passed"]:
            break
        folders=[d/f"{phase}-{i}"/a for d,a in ((reference,"current"),(trial,"challenger")) for i in (1,2)]
        if phase=="confirmation" and not all((f/"verified-decisions.json").exists() for f in folders):
            break
        rec=score_phase(trial,reference,phase,plan[phase],plan.get("profiles"))
        if stages:
            check(rec["identities"]==stages["screen"]["identities"],"A policy or its runtime changed during confirmation")
        stages[phase]=rec
    report=dict(stages=stages,verdict=verdict(stages),reliability=None)
    if report["verdict"]=="qualified improvement" and "reliability" in plan and all(
            (trial/f"reliability-{i}/challenger/verified-decisions.json").exists() for i in (1,2)):
        report["reliability"]=score_reliability(trial,plan,stages["screen"]["identities"]["challenger"])
    return report


def run(trial, sources, until, cache):
    with locked(trial/".run.lock"):
        for arm,src in zip(ARMS,sources,strict=True):
            if src:
                put_profile(src.resolve(),trial/"players"/arm)
            check((trial/"players"/arm/FILES[0]).exists(),f"Supply --{arm} to initialize the trial")
        plan=reserve(trial)
        check(all(signature(ROOT/f)==h for f,h in plan["eval_code"].items()),"Evaluator changed; start a new trial")
        check(plan["profiles"]=={a:identity(trial/"players"/a) for a in ARMS},"Frozen evaluation player changed")
        stages={}
        for phase in ("screen","confirmation","reliability"):
            blocks=plan[phase] if until!="quick" else [b[::5] for b in plan["screen"]]
            arms=("challenger",) if phase=="reliability" else ARMS
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs=[pool.submit(play_block,trial/"players"/a,trial/f"{phase}-{i}"/a,b,cache)
                      for i,b in enumerate(blocks,1) for a in arms]
                for job in jobs:
                    job.result()
            folder_info.cache_clear()
            if phase=="reliability":
                report["reliability"]=score_reliability(trial,plan,stages["screen"]["identities"]["challenger"])
            else:
                rec=score_phase(trial,trial,phase,blocks,plan["profiles"])
                if phase=="confirmation":
                    check(rec["identities"]==stages["screen"]["identities"],"Policy changed during confirmation")
                stages[phase]=rec
                report=dict(stages=stages,verdict="quick feedback only" if until=="quick" else verdict(stages),reliability=None)
            save(trial/("quick.json" if until=="quick" else "scorecard.json"),report)
            if until=="quick" or until==phase or (phase!="reliability" and not rec["passed"]):
                break
        return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    compare=sub.add_parser("compare",help="Score completed, already verified native match folders")
    compare.add_argument("study",type=Path)
    compare.add_argument("--reference-root",type=Path,help="Paired incumbent fixtures stored under another study")
    compare.add_argument("--out",type=Path,required=True)
    live=sub.add_parser("run",help="Freeze players, play paired fixtures, verify and write the scorecard")
    live.add_argument("trial",help="A name under runs/hard-evals")
    for arm in ARMS:
        live.add_argument("--"+arm,type=Path,help="Player folder, required on first run")
    live.add_argument("--until",choices=("quick","screen","confirmation","reliability"),default="reliability")
    live.add_argument("--cache",type=Path,default=CACHE)
    args=parser.parse_args()
    if args.command=="compare":
        study=args.study.resolve()
        check(args.out.resolve() not in {study/name for name in ("design.json","decision.json","screen.json","confirmation.json")},
              "Choose a separate scorecard output")
        report=archived(study,(args.reference_root or study).resolve())
        args.out.parent.mkdir(parents=True,exist_ok=True)
        save(args.out,report)
    else:
        check(Path(args.trial).name==args.trial and args.trial not in (".","..",""),"Use a trial name, without a path")
        trial=TRIALS/args.trial
        trial.mkdir(parents=True,exist_ok=True)
        report=run(trial,[args.current,args.challenger],args.until,args.cache.resolve())
    print(report["verdict"],flush=True)
    for k,r in report["stages"].items():
        print(k,r["matches"],r["totals"],"failed checks",[k for k,v in r["checks"].items() if not v],flush=True)
    if report["reliability"] is not None:
        print("Independent clean-win check",report["reliability"],flush=True)


if __name__=="__main__":
    main()
