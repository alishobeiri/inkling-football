"""Count every completed incumbent confirmation in the standard Hard suite at the showcase freeze."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from hard_evals import TRIALS, check, identity, read, signature, verified_game
from match_analysis import score_totals
from match_store import save
from qualify_inkling import ROOT


OUT = ROOT/"runs/showcase"
TRIAL = TRIALS/"cover-at-first-box-disagreement-v1"


def inspect(job):
    path,seeds,profile = job
    check(identity(path)==profile,"Different player")
    proof = read(path/"verified-decisions.json")
    check({r["seed"] for r in proof} == set(seeds),"Incomplete fixture block")
    rows = [dict(seed=s,score=verified_game(path,s)["score"]) for s in seeds]
    return dict(folder=str(path.relative_to(ROOT)),proof_sha256=signature(path/"verified-decisions.json"),games=rows)


def main():
    current = identity(TRIAL/"players/current")
    jobs = []
    for f in sorted(TRIALS.glob("*/design.json")):
        if f.stat().st_mtime >= (TRIAL/"design.json").stat().st_mtime:
            continue
        design = read(f)
        if design.get("profiles",{}).get("current") != current:
            continue
        for i,seeds in enumerate(design.get("confirmation",[]),1):
            folder = f.parent/f"confirmation-{i}"/"current"
            if (folder/"verified-decisions.json").is_file():
                jobs.append((folder,seeds,current))
    reliability = read(TRIALS/"reports/incumbent-reliability.json")
    for i,block in enumerate(reliability["opponents"],1):
        jobs.append((Path(reliability["archive"])/f"block-{i}",[r["seed"] for r in block],current))
    with ProcessPoolExecutor(2) as pool:
        blocks = list(pool.map(inspect,jobs))
    games = [r for block in blocks for r in block["games"]]
    check(len(games)==len({r["seed"] for r in games}),"Repeated kickoff")
    result = score_totals([r["score"] for r in games])
    OUT.mkdir(exist_ok=True)
    save(OUT/"incumbent-held-out.json",dict(method="All completed normal-suite confirmation blocks for this exact "
        "incumbent available at the new candidate's freeze, plus its two independent reliability blocks. "
        "Different seeds in every match. Excludes development matches.",profile=current,matches=len(games),totals=result,blocks=blocks))
    print(len(games),result,flush=True)


if __name__=="__main__":
    main()
