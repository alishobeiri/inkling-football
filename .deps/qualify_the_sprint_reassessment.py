"""Check the frozen sprint coaching through the normal player and native verifier."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile
from time import sleep

from compare_clean_defenses import frozen_json
from defensive_duel_speed import runtime
from hard_evals import CACHE, TRIALS, check, identity, play_block, put_profile, read, reserve, run, signature, verified_game
from match_store import save
from phase_controls import prompt_keys
from player_context import messages_at
from sampling_protocol import displayed_keys
from play_defensive_context_through_full_time import PARENT, study


POLICY = "reassess-duel-speed"
OUT = TRIALS/"reassess-duel-speed-v1"


def prepare():
    experiment = study(POLICY)
    check(read(experiment/"scorecard.json")["passed"],"Public speed coaching failed")
    design = read(experiment/"design.json")
    source = PARENT/"players/current"
    check(design["source"] == identity(source),"Different incumbent")
    cfg = design["coaching"]
    runtime(cfg)
    current, challenger = (OUT/"players"/s for s in ("current","challenger"))
    put_profile(source,current)
    challenger.mkdir(exist_ok=True,parents=True)
    frozen_json(challenger/"features.json",dict(read(current/"features.json"),reassess_duel_speed=cfg))
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        if not (challenger/name).exists():
            copyfile(current/name,challenger/name)
        check(signature(current/name)==signature(challenger/name),"Source model or tactics differ")
    plan=reserve(OUT)
    check(plan["screen"] == design["fixtures"], "Different public fixtures")
    return plan, current, challenger


def check_block(job):
    i, seeds, challenger = job
    dest=OUT/f"screen-{i}/challenger"
    # Pick two fixtures per block using seed order alone.
    selected=seeds[:2]
    play_block(challenger,dest,selected,CACHE)
    checks=[]
    for seed in selected:
        record=read(study(POLICY)/POLICY/f"seed-{seed}.json")["records"][0]
        start=record["first_changed_frame"]
        baseline=verified_game(PARENT/f"screen-{i}/current",seed)
        actual=verified_game(dest,seed)
        old=baseline["decisions"]
        tape="".join(r["reply"] for r in old) if start is None else "".join(r["reply"] for r in old[:start])+record["buttons"]
        rows=actual["decisions"]
        check(len(tape)==len(rows)==3001 and "".join(r["reply"] for r in rows)==tape
              and actual["score"]==record["challenger"],"Production input sequence differs from experiment")
        check(all(r["state"]==s["state"] for r,s in zip(rows[:start+1] if start is not None else rows,old)),
              "Different native state before first changed action")
        counts=Counter()
        for t,row in enumerate(rows):
            if tag:=row.get("reassess_duel_speed"):
                prompt=messages_at(actual,t)
                check(row["reply"] in displayed_keys(prompt[1]["content"],prompt_keys(prompt[0]["content"])),
                      "Reconstructed choice absent from sprint menu")
                counts["offers_"+tag["stage"]]+=1
                after=rows[t+1]["state"] if t+1<len(rows) else actual["final_state"]
                key=row["reply"]
                if key in ("R","r") and key!=tag["original"]:
                    counts["requested_"+key]+=1
                    counts["applied_"+key]+=int(("sprint" in after["sticky"])==(key=="r"))
        checks.append(dict(seed=seed,score=actual["score"],native_decisions=len(rows),
                           first_changed_frame=start,coaching=counts))
    return checks


def link_verified_public_baselines(plan):
    for i,seeds in enumerate(plan["screen"],1):
        original=PARENT/f"screen-{i}/current"
        dest=OUT/f"screen-{i}/current"
        put_profile(original,dest)
        for name in ("player.txt","settings.json","verified-decisions.json",*(f"match-{s}.json" for s in seeds)):
            path=dest/name
            if not path.exists():
                if name.startswith("match-"):
                    path.symlink_to((original/name).resolve())
                else:
                    copyfile(original/name,path)
            check(signature(path)==signature(original/name),"Public baseline changed")


def main():
    plan,current,challenger=prepare()
    with ThreadPoolExecutor(2) as pool:
        blocks=list(pool.map(check_block,[(i,s,challenger) for i,s in enumerate(plan["screen"],1)]))
    checks=[r for block in blocks for r in block]
    save(OUT/"native-entrypoint-check.json",checks)
    print("Verified production player",checks,flush=True)
    for policy in (POLICY+"-archive",POLICY+"-confirmation"):
        result=study(policy)/"scorecard.json"
        while not result.exists():
            sleep(30)
        if not read(result)["passed"]:
            print(policy,"missed full-match criteria; incumbent retained",flush=True)
            return
    link_verified_public_baselines(plan)
    report=run(OUT,[current,challenger],"reliability",CACHE)
    print(report["verdict"],report.get("reliability"),flush=True)


if __name__=="__main__":
    main()
