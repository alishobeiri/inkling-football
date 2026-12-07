"""Cross-check the score-dependent defender in the regular evaluator and play fresh Hard fixtures."""
from shutil import copyfile

from compare_clean_defenses import frozen_json
from hard_evals import CACHE, TRIALS, check, identity, play_block, put_profile, read, reserve, run, verified_game
from match_store import save
from play_defensive_context_through_full_time import PARENT, TAG, study


OUT = TRIALS/"protect-clean-lead-v1"


def main():
    experiment=study("protect-lead")
    card=read(experiment/"scorecard.json")
    if not card["passed"]:
        print("Score-dependent prompt retained the incumbent",flush=True)
        return
    baseline=PARENT/"players/current"
    original=PARENT/"players/challenger"
    source=read(experiment/"design.json")
    check(source["source"]==identity(baseline),"Different comparator")
    current, player=(OUT/"players"/k for k in ("current","challenger"))
    put_profile(baseline,current)
    player.mkdir(parents=True,exist_ok=True)
    fs=read(baseline/"features.json")
    check(read(original/"features.json")==dict(fs,**source["coaching"]),"Different defensive profile")
    fs[TAG]=dict(source["coaching"][TAG],only_while_leading=True)
    frozen_json(player/"features.json",fs)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        p=player/name
        if not p.exists():
            copyfile(baseline/name,p)
        check(p.read_bytes()==(original/name).read_bytes(),"Different tactics or checkpoint")
    plan=reserve(OUT)
    check(plan["screen"]==source["fixtures"],"Different public set")
    # The same incumbent has already completed these fixtures under this evaluator.
    for i,seeds in enumerate(plan["screen"],1):
        src=TRIALS/"own-goal-running-line-v1"/f"screen-{i}"/"current"
        dest=OUT/f"screen-{i}"/"current"
        dest.mkdir(exist_ok=True,parents=True)
        for name in ("player.txt","verified-decisions.json"):
            if not (dest/name).exists():
                copyfile(src/name,dest/name)
        for seed in seeds:
            p=dest/f"match-{seed}.json"
            if not p.exists():
                p.symlink_to(src/p.name)
    records=[read(experiment/"protect-lead"/f"seed-{s}.json")["records"][0] for s in plan["screen"][0]]
    changed=[r for r in records if r["first_changed_frame"] is not None]
    selected=changed[:3] + [next(r for r in records if r["first_changed_frame"] is None)]
    folder=OUT/"screen-1/challenger"
    play_block(player,folder,[r["seed"] for r in selected],CACHE)
    checks=[]
    for r in selected:
        s=r["seed"]
        g=verified_game(folder,s)
        old=verified_game(PARENT/"screen-1/current",s)
        start=r["first_changed_frame"] if r["first_changed_frame"] is not None else len(g["decisions"])
        check(all((a["state"],a["reply"])==(b["state"],b["reply"]) for a,b in
                  zip(g["decisions"][:start],old["decisions"][:start],strict=True)),"Changed prefix")
        check("".join(q["reply"] for q in g["decisions"][start:])==r.get("buttons","") and
              g["score"]==r["challenger"],"Standalone and production differ")
        check(all(q["state"]["score"][0]>q["state"]["score"][1] for q in g["decisions"] if q.get(TAG)),
              "Defender coached before taking lead")
        checks.append(dict(seed=s,decisions=g["frames"],score=g["score"],first_changed=start if start<3001 else None))
    save(OUT/"native-entrypoint-check.json",checks)
    print("Production player agrees on every input",checks,flush=True)
    report=run(OUT,[current,player],"reliability",CACHE)
    print(report["verdict"],report.get("reliability"),flush=True)


if __name__=="__main__":
    main()
