"""Reserve fresh paired Hard games for the loose-ball switch after both development cohorts pass."""
from pathlib import Path
from shutil import copyfile
from time import sleep

from branch_return_run import collect
from compare_challenge_followthrough import controls
from compare_clean_defenses import frozen_json
from hard_eval_metrics import comparison
from hard_evals import CACHE,TRIALS,check,identity,play_block,read,reserve,signature,verified_game
from match_store import save
import play_defensive_context_through_full_time as matches
from test_counterattack_outlet_context import cached_player


PLAYERS=(("current","reassess-duel-speed","sprint-reference-for-fresh-loose-switch"),
         ("challenger","switch-for-loose-ball","loose-switch-on-fresh-games"))
OUT=TRIALS/"loose-switch-confirmation-v1"


def main():
    for suffix in ("","-archive"):
        folder=matches.study("switch-for-loose-ball"+suffix)
        direct=folder/"against-sprint-player.json"
        while not direct.is_file():
            sleep(20)
        if not (read(direct)["passed"] and read(folder/"scorecard.json")["passed"]):
            print("No fresh fixtures used. The switch missed its development comparison.",flush=True)
            return
    source=matches.PARENT/"players/current"
    for arm,base,key in PLAYERS:
        cfg=matches.settings(key)
        check(cfg==read(matches.study(base)/"design.json")["coaching"]==read(matches.study(base+"-archive")/"design.json")["coaching"],
              "Frozen fresh player differs from development")
        profile=OUT/"players"/arm
        profile.mkdir(parents=True,exist_ok=True)
        for name in ("sampler-checkpoint.txt","tactics.txt"):
            if not (profile/name).exists():
                copyfile(source/name,profile/name)
            check(signature(profile/name)==signature(source/name),"Base model or tactics changed")
        frozen_json(profile/"features.json",dict(base=read(source/"features.json"),experimental_full_match_policy=key,coaching=cfg))
    plan=reserve(OUT)
    flat={i for block in plan["confirmation"] for i in block}
    check(len(flat)==40,"Repeated fresh fixture")
    for arm,base,key in PLAYERS:
        for suffix in ("","-archive"):
            old=read(matches.study(base+suffix)/"design.json")
            check(flat.isdisjoint(s for b in old["fixtures"] for s in b),"Fresh and development games overlap")
        dest=matches.study(key)
        dest.mkdir(exist_ok=True)
        frozen_json(dest/"design.json",dict(source=identity(source),fixtures=plan["confirmation"],coaching=matches.settings(key),
            method="Apply this frozen experimental coach to every eligible tick on the same new Hard kickoffs. "
            "Use the original source player to reconstruct a shared native prefix, then verify every suffix "
            "state through full time. The two competing experimental players use their own subsequent states."))
    frozen_json(OUT/"paired-method.json",dict(code=signature(Path(__file__)),source=identity(source),
        entry=signature(Path(matches.__file__)),profiles={arm:identity(OUT/"players"/arm) for arm,_,_ in PLAYERS},
        method="Experimental full-match entry point. Complete both twenty-game blocks before reporting the "
        "direct comparison of the frozen sprint and loose-ball-switch players. Fresh scores are excluded from coaching."))
    pairs=[]
    for i,seeds in enumerate(plan["confirmation"],1):
        root=OUT/f"confirmation-{i}"/"baseline-source"
        play_block(source,root,seeds,CACHE)
        paths=[root/f"match-{s}.json" for s in seeds]
        cache=cached_player(root)
        try:
            for _,_,key in PLAYERS:
                collect(paths,key,cache,matches.study(key),matches.__file__)
        finally:
            cache.db.close()
            for c in cache.specialists.values():
                c.db.close()
        for seed,p in zip(seeds,paths,strict=True):
            g=verified_game(root,seed)
            a,b=(read(matches.study(key)/key/f"seed-{seed}.json")["records"][0] for _,_,key in PLAYERS)
            check(a["source_sha256"]==b["source_sha256"]==signature(p),"Different fresh kickoff")
            parent="".join(row["reply"] for row in g["decisions"])
            left,right=(controls(r,parent) for r in (a,b))
            first=next((t for t,(x,y) in enumerate(zip(left,right,strict=True)) if x!=y),None)
            if first is None:
                check(a["challenger"]==b["challenger"] and a.get("end")==b.get("end"),"Equal fresh inputs diverged")
            else:
                check(any(e["tick"]==first and e["key"]==right[first]=="w" and e["original"]==left[first]
                          for e in b["bypassed_choices"]),"First fresh change was not the switch")
            pairs.append(dict(seed=seed,block=i,current=a["challenger"],challenger=b["challenger"],first_changed_frame=first))
    result=comparison(pairs)
    save(OUT/"fresh-against-sprint.json",dict(**result,pairs=pairs))
    print(result["totals"],result["passed"],flush=True)


if __name__=="__main__":
    main()
