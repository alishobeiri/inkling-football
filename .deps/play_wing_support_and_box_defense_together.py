"""Play both targeted instructions together and check for interactions on the same Hard fixtures."""
from pathlib import Path
from time import sleep
import sys

from box_entry_read import SYSTEM, opening
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from hard_eval_metrics import comparison
from hard_evals import TRIALS, check, read, signature, verified_game
from manage_a_clean_lead_on_the_wing import OUT as WING, eligible, player
from match_store import save
from offer_a_different_run_in_the_box import PLAYER
from outlet_pass_intent import pair
from play_the_distinct_box_directions import OUT as BOX,brief
from replay_box_entry_choices import fixtures
from test_counterattack_outlet_context import cached_player
from test_kicks_while_running_at_our_goal import engine


OUT=TRIALS/"wing-support-and-box-defense-v1"


def play(path,group):
    seed=int(path.stem[6:])
    game=verified_game(path.parent,seed)
    rows=game["decisions"]
    def record(folder):
        [value]=read(folder/group/path.name.replace("match-","seed-"))["records"]
        check(value["source_sha256"]==signature(path),"Different original match")
        return value
    wing,box=record(WING),record(BOX)
    changes=[r["first_changed_frame"] for r in (wing,box) if r["first_changed_frame"] is not None]
    dest=OUT/group/path.name.replace("match-","seed-")
    if not changes:
        save(dest,dict(records=[dict(seed=seed,current=game["score"],challenger=game["score"],
            decisions=len(rows),first_changed_frame=None,source_sha256=signature(path))]))
        return
    start=min(changes)
    # Until the first intervention the pitch and both players' action histories are identical.
    coach=player()
    previous_votes={v["tick"]:v for v in wing.get("changes",[]) if v["tick"]<start}
    memory={}
    for i,r in enumerate(rows[:start]):
        s=r["state"]
        opening(memory,i,s)
        if not eligible(s,r["reply"]):
            continue
        def recorded(messages):
            vote=previous_votes[i]
            check(messages[1]["content"]==vote["votes"]["message"],"Wing prefix menu changed")
            return vote["key"]
        answer,tag=coach(s,r["reply"],recorded)
        check((tag is not None)==(i in previous_votes) and answer==r["reply"],"Wing prefix decision changed")
    fs=read(PLAYER/"features.json")
    history=rows[max(0,start-4):start].copy()
    index=start
    def choose_both(s,usual,choose,**unused):
        nonlocal index
        history.append(dict(state=s))
        answer,tag=coach(s,usual,choose)
        if opening(memory,index,s):
            check(tag is None,"Attacking and defending at the same time")
            result=brief(history,len(history)-1,usual,fs)
            if result:
                alternative,text=result
                answer=choose(pair(SYSTEM,text))
                check(answer in (usual,alternative),"Unlisted defensive decision")
                tag=dict(message=text,answer=answer)
        history[-1]["reply"]=answer
        del history[:-4]
        index+=1
        return answer,tag
    left=rows[start]["state"]["steps_left"]
    engine(path,group,output=OUT,select_kick=choose_both,full_match=True,eligible=lambda s,k:s["steps_left"]==left)
    check(index==len(rows) and read(dest)["records"][0]["first_changed_frame"]==start,
          "Combined policy did not reproduce first changed action")


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),wing=signature(WING/"design.json"),
        box=signature(BOX/"design.json"),method="The two prompts passed the initial forty games separately. "
        "Keep both exact instructions and triggers. They operate in disjoint possession phases. Require both "
        "full-match development groups to pass, then compare with individual candidates before one fresh test. "
        "Use independently verified identical prefixes up to the first change by either coach, restore its "
        "memory, then ask the hosted player for each action to full time and verify every changed pitch state."))
    passed=True
    for group in ("public","archived"):
        while not all((d/(group+"-scorecard.json")).is_file() for d in (WING,BOX)):
            sleep(5)
        paths=fixtures()[group]
        cache=cached_player(paths[0].parent)
        try:
            rows=collect(paths,group,cache,OUT,__file__)
        finally:
            cache.db.close()
            for c in cache.specialists.values():
                c.db.close()
        check(len(rows)==len(paths) and all(r["decisions"]==3001 for r in rows),"Missing full game")
        result=comparison(rows)
        save(OUT/(group+"-scorecard.json"),result)
        print(group,result["totals"],result["passed"],flush=True)
        passed &= result["passed"]
    save(OUT/"decision.json",dict(advance=passed))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        play(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
