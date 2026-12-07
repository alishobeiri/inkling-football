"""Play the one development-selected player against the incumbent on forty untouched Hard starts."""
from concurrent.futures import ThreadPoolExecutor
from shutil import copyfile
from time import sleep

from compare_clean_defenses import frozen_json
from hard_eval_metrics import comparison,reliability
from hard_evals import CACHE,check,first_difference,identity,play_block,put_profile,read,signature,verified_game
from match_store import save
from replay_box_entry_choices import fixtures
from select_the_wing_and_box_finalist import BOX_PLAYER,CANDIDATES,OUT,batches,folder
from wing_outlet_context import runtime as wing_runtime


def profile(name):
    current=BOX_PLAYER/"players/current"
    base=BOX_PLAYER/"players/challenger" if name in ("box","both") else current
    dest=OUT/"players/challenger"
    if name=="box":
        put_profile(base,dest)
    else:
        dest.mkdir(exist_ok=True,parents=True)
        for f in ("tactics.txt","sampler-checkpoint.txt"):
            if not (dest/f).exists():
                copyfile(base/f,dest/f)
            check(signature(base/f)==signature(dest/f),"Different tactics or model weights")
        frozen_json(dest/"features.json",dict(read(base/"features.json"),wing_outlet=True))
    frozen_json(OUT/"player.json",dict(name=name,identity=identity(dest),wing_runtime=wing_runtime() if name!="box" else None))
    return dest


def prove(name,player):
    if name=="box":
        check(identity(player)==identity(BOX_PLAYER/"players/challenger"),"Different verified box policy")
        result=read(BOX_PLAYER/"entrypoint.json")
        check(len(result)==3 and all(r["verified_buttons"]==3001 for r in result.values()),"Missing known-game proof")
        return result
    examples={}
    for p in fixtures()["public"]:
        [r]=read(CANDIDATES[name]/"public"/p.name.replace("match-","seed-"))["records"]
        def won_cleanly(s):
            return s[0]>s[1]==0
        k=("no new action" if r["first_changed_frame"] is None else
           "clean result changed" if won_cleanly(r["current"])!=won_cleanly(r["challenger"]) else "other change")
        examples.setdefault(k,(p,r))
    check(len(examples)==3,"Missing known-game cases")
    dest=OUT/"normal-entrypoint"
    play_block(player,dest,[r["seed"] for _,r in examples.values()],CACHE)
    proofs={}
    for k,(p,r) in examples.items():
        seed=r["seed"]
        g=verified_game(dest,seed)
        expected="".join(d["reply"] for d in verified_game(p.parent,seed)["decisions"])
        if "buttons" in r:
            expected=expected[:r["tick"]]+r["buttons"]
        check(g["score"]==r["challenger"] and "".join(d["reply"] for d in g["decisions"])==expected,
              "Different normal full-game trajectory")
        proofs[k]=dict(seed=seed,score=g["score"],verified_buttons=len(expected))
    return proofs


def main():
    design=read(OUT/"design.json")
    while not (OUT/"selection.json").exists():
        sleep(5)
    name=read(OUT/"selection.json")["selected"]
    check(name in CANDIDATES,"No eligible finalist")
    player=profile(name)
    proofs=prove(name,player)
    frozen_json(OUT/"entrypoint.json",proofs)
    for stage in ("confirmation","reliability"):
        jobs=batches(design[stage])
        def play(job):
            i,block=job
            play_block(player,folder(stage,i,"challenger"),block,CACHE)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(play,jobs))
        if stage=="confirmation":
            while not (OUT/"baseline-ready.json").exists():
                sleep(5)
        pairs=[]
        for i,block in jobs:
            for seed in block:
                b=verified_game(folder(stage,i,"challenger"),seed)
                if stage=="confirmation":
                    a=verified_game(folder(stage,i,"current"),seed)
                    pairs.append(dict(seed=seed,current=a["score"],challenger=b["score"],first_changed_frame=first_difference(a,b)))
                else:
                    pairs.append(dict(seed=seed,score=b["score"]))
        result=comparison(pairs) if stage=="confirmation" else reliability([pairs[:20],pairs[20:]])
        save(OUT/(stage+"-result.json"),dict(player=identity(player),report=result,fixtures=pairs))
        print(stage,result,flush=True)
        if not result["passed"]:
            save(OUT/"decision.json",dict(selected=name,confirmed=stage=="reliability",reliable=False,stopped_at=stage))
            return
    save(OUT/"decision.json",dict(selected=name,confirmed=True,reliable=True))


if __name__=="__main__":
    main()
