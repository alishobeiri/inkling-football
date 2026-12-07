"""Play the short box-entry menu through full time with Inkling responding to its own choices."""
from pathlib import Path
import sys

from box_entry_read import SYSTEM, observation, opening
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from hard_eval_metrics import comparison
from hard_evals import check, read, signature, verified_game
from match_store import save
from offer_a_different_run_in_the_box import OUT as SHORT, PLAYER, offer
from outlet_pass_intent import pair
from replay_box_entry_choices import fixtures
from test_counterattack_outlet_context import cached_player
from test_kicks_while_running_at_our_goal import engine


OUT=SHORT/"plain-full-matches"


def brief(rows,t,usual,fs):
    proposed=offer(dict(decisions=rows,features=fs),t,usual,fs["box_entry_read"])
    if proposed:
        _,alternative=proposed
        return alternative,observation(rows[t]["state"],(usual,alternative),fs["defend_wide_delivery"]["approach_model"])


def play_one(path,group):
    seed=int(path.stem[6:])
    g=verified_game(path.parent,seed)
    rows=g["decisions"]
    fs=read(PLAYER/"features.json")
    prior={r["tick"]:r for r in read(SHORT/(group+"-picks.json")) if r["seed"]==seed}
    memory={}
    start=None
    for i,r in enumerate(rows):
        before=dict(memory)
        if not opening(memory,i,r["state"]):
            continue
        ans=brief(rows,i,r["reply"],fs)
        if i in prior:
            saved=prior[i]
            check(bool(ans)==bool(saved["details"]), "Different availability at the same pitch position")
            if ans:
                check(ans[1]==saved["details"]["plain_prompt"],"Different menu for the same trajectory")
                if saved["selected"]["plain"]==r["reply"]:
                    continue
        if ans:
            start=i
            memory=before
            break
    if start is None:
        save(OUT/group/path.name.replace("match-","seed-"),dict(records=[dict(seed=seed,current=g["score"],
            challenger=g["score"],first_changed_frame=None,decisions=len(rows),source_sha256=signature(path))]))
        return
    history=rows[max(0,start-4):start].copy()
    index=start
    def choose_direction(s,usual,choose,**unused):
        nonlocal index
        history.append(dict(state=s))
        answer,details=usual,None
        if opening(memory,index,s):
            result=brief(history,len(history)-1,usual,fs)
            if result:
                alternative,text=result
                answer=choose(pair(SYSTEM,text))
                check(answer in (usual,alternative),"Unlisted movement")
                details=dict(message=text,answer=answer)
        if index==start and index in prior:
            check(answer==prior[index]["selected"]["plain"],"Different hosted replay at the first change")
        history[-1]["reply"]=answer
        del history[:-4]
        index+=1
        return answer,details
    left=rows[start]["state"]["steps_left"]
    engine(path,group,output=OUT,select_kick=choose_direction,full_match=True,eligible=lambda s,k:s["steps_left"]==left)
    check(index==len(rows),"Player stopped before full time")


def main():
    groups=fixtures()
    OUT.mkdir(exist_ok=True)
    for group,h in (("public","5s"),("archived","5s"),("supplement","12s")):
        totals=read(SHORT/(group+"-result.json"))["totals"][h]
        a,b=totals["usual"],totals["plain"]
        check(b["ga"]<a["ga"] and b["gf"]>=a["gf"] and b["penalties"]<=a["penalties"],
              "Short menu failed replay criterion")
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),context=signature(Path(offer.__code__.co_filename)),
        player=signature(PLAYER/"features.json"),choice="plain",method="Select the shorter menu after inspecting first "
        "two development groups and checking an additional 40 games at 12 seconds. Reuse verified identical game "
        "prefixes and previously sampled menus. Once a button differs, simulate the entire rest of the match "
        "with the player reacting each tick, and replay its new inputs to verify every pitch state. Require "
        "both complete full-time development groups to pass before a genuinely fresh paired comparison."))
    passed=True
    for group in ("public","archived"):
        paths=groups[group]
        cache=cached_player(paths[0].parent)
        try:
            results=collect(paths,group,cache,OUT,__file__)
        finally:
            cache.db.close()
            for client in cache.specialists.values():
                client.db.close()
        check(len(results)==len(paths) and all(r["decisions"]==3001 for r in results),"Incomplete full-time cohort")
        report=comparison(results)
        save(OUT/(group+"-scorecard.json"),report)
        print(group,report["totals"],report["passed"],flush=True)
        passed &= report["passed"]
    save(OUT/"decision.json",dict(advance=passed))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        play_one(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
