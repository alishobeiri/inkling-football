"""Verify the normal player on known trajectories and play newly reserved, paired Hard fixtures."""
from concurrent.futures import ThreadPoolExecutor
from shutil import copyfile

from compare_clean_defenses import frozen_json
from hard_eval_metrics import comparison, reliability
from hard_evals import CACHE, TRIALS, check, first_difference, identity, play_block, put_profile, read, reserve, verified_game
from match_store import save
from play_the_box_entry_comparison import TRIAL as PARENT
from replay_box_entry_choices import fixtures
from try_cover_at_the_first_box_disagreement import OUT as DEVELOPMENT


TRIAL = TRIALS / "cover-at-first-box-disagreement-v1"


def prepare():
    check(read(DEVELOPMENT/"decision.json")["advance"],"Development did not pass")
    current, candidate = (TRIAL/"players"/a for a in ("current","challenger"))
    put_profile(PARENT/"players/current",current)
    original = PARENT/"players/challenger"
    candidate.mkdir(parents=True,exist_ok=True)
    for file in ("tactics.txt","sampler-checkpoint.txt"):
        if not (candidate/file).exists():
            copyfile(original/file,candidate/file)
    frozen_json(candidate/"features.json",dict(read(original/"features.json"),choose_box_scheme_by_cover=True))
    plan = reserve(TRIAL)
    check(plan["profiles"] == {"current":identity(current),"challenger":identity(candidate)},"Player changed")
    return plan


def prove():
    # Replay one example of each route, including an unchanged match.
    found = {}
    for split,stage in (("public","screen"),("archived","separate")):
        paths = fixtures()[split]
        for i,p in enumerate(read(DEVELOPMENT/(split+".json"))["pairs"]):
            kind = "unchanged" if p["first_disagreement"] is None else "accepted" if p["used_coaching"] else "declined"
            if kind not in found:
                path = paths[i]
                ref = PARENT/f"{stage}-{i//20+1}"/"challenger"/path.name if p["used_coaching"] else path
                found[kind] = (p["seed"],ref)
    check(len(found)==3,"A player route is missing")
    dest = TRIAL/"entrypoint-check"
    play_block(TRIAL/"players/challenger",dest,[s for s,p in found.values()],CACHE)
    proofs = {}
    for kind,(seed,path) in found.items():
        actual,expected = (verified_game(f,seed) for f in (dest,path.parent))
        check(first_difference(actual,expected) is None,"Live player diverged from its full reference trajectory")
        proofs[kind] = dict(seed=seed,score=actual["score"],verified_decisions=len(actual["decisions"]))
    save(TRIAL/"entrypoint-check.json",proofs)


def run_chunk(job):
    idx,seeds,phase = job
    arms = ("current","challenger") if phase=="confirmation" else ("challenger",)
    dirs = {}
    for arm in arms:
        dirs[arm] = TRIAL/f"{phase}-batch-{idx+1}"/arm
        play_block(TRIAL/"players"/arm,dirs[arm],seeds,CACHE)
    rows = []
    for seed in seeds:
        b = verified_game(dirs["challenger"],seed)
        if phase=="confirmation":
            a = verified_game(dirs["current"],seed)
            rows.append(dict(seed=seed,current=a["score"],challenger=b["score"],first_changed_frame=first_difference(a,b)))
        else:
            rows.append(dict(seed=seed,score=b["score"]))
    return rows


def main():
    plan = prepare()
    print("Reserved forty new paired Hard matches",flush=True)
    with ThreadPoolExecutor(4) as pool:
        proof = pool.submit(prove)
        for phase in ("confirmation","reliability"):
            seeds = sum(plan[phase],[])
            futures = [pool.submit(run_chunk,(i//5,seeds[i:i+5],phase)) for i in range(0,len(seeds),5)]
            proof.result()
            rows = [r for task in futures for r in task.result()]
            if phase=="confirmation":
                report = comparison(rows)
            else:
                report = reliability([rows[:20],rows[20:]])
            save(TRIAL/(phase+".json"),dict(report=report,fixtures=rows))
            print(phase,report,flush=True)
            if not report["passed"]:
                save(TRIAL/"decision.json",dict(promote=phase=="reliability",reliable=False,stopped_at=phase))
                return
    save(TRIAL/"decision.json",dict(promote=True,reliable=True))


if __name__=="__main__":
    main()
