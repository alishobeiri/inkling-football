"""Let Inkling use a qualified read of a risky outlet during full Hard matches."""
from collections import deque
from pathlib import Path
import sys
from time import sleep

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from hard_eval_metrics import comparison
from hard_evals import check, read, signature, verified_game
from identify_vulnerable_outlet_passes import OUT as RISK
from match_store import save
from outlet_pass_intent import pair
from replay_box_entry_choices import fixtures
from replay_the_way_out_of_an_own_half_turnover import OUT as BRANCHES, SYSTEM, menu
from test_counterattack_outlet_context import cached_player
from test_kicks_while_running_at_our_goal import engine

OUT=BRANCHES/"full-matches"


def play(path,group):
    selected=read(BRANCHES/"decision.json")["selected"]
    check(selected in ("basic","valued"),"The outlet passed neither branch comparison")
    head=read(RISK/"estimates.json")["passing"]
    g=verified_game(path.parent,int(path.stem[6:]))
    rows=g["decisions"]
    start=next((i for i,r in enumerate(rows) if menu(rows,i,r["reply"],head)),None)
    if start is None:
        dest=OUT/group/path.name.replace("match-","seed-")
        save(dest,dict(records=[dict(seed=g["seed"],decisions=len(rows),source_sha256=signature(path),
                                    current=g["score"],challenger=g["score"],first_changed_frame=None)]))
        return
    history=deque(rows[max(0,start-16):start],maxlen=16)
    next_review=start
    tick=start
    def decide(s,usual,choose,**unused):
        nonlocal next_review,tick
        current=tick
        tick+=1
        row=dict(frame=current,state=s)
        history_now=[*history,row]
        proposed=menu(history_now,len(history_now)-1,usual,head) if current>=next_review else None
        picked=usual
        tag=None
        if proposed:
            basic,valued,options=proposed
            text=valued if selected=="valued" else basic
            picked=choose(pair(SYSTEM,text))
            check(picked in options["options"],"Unlisted own-half match action")
            next_review=current+10
            tag=dict(answer=picked,message=text)
        row["reply"]=picked
        history.append(row)
        return picked,tag
    engine(path,group,output=OUT,select_kick=decide,full_match=True,
           eligible=lambda s,k:s["steps_left"]==rows[start]["state"]["steps_left"])
    check(tick==len(rows),"Own-half player stopped early")


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),branch=signature(BRANCHES/"design.json"),
        method="Use the prespecified winning wording from the 8 s replay only if it qualifies in both fixture groups. "
        "Start with unchanged full Hard matches, apply the identical public-state outlet read, and let Inkling choose "
        "every button after a change. Wait one simulated second after a review before asking again. Verify all states "
        "and compare all 40 public and 60 separate full matches, including unchanged kickoffs."))
    while not (BRANCHES/"decision.json").exists():
        sleep(5)
    if read(BRANCHES/"decision.json")["selected"] is None:
        save(OUT/"decision.json",dict(advance=False,played=False,reason="No outlet wording met the branch criteria"))
        return
    passed=True
    for group in ("public","archived"):
        paths=fixtures()[group]
        cache=cached_player(paths[0].parent)
        try:
            rows=collect(paths,group,cache,OUT,__file__)
        finally:
            cache.db.close()
            for c in cache.specialists.values():
                c.db.close()
        check(len(rows)==len(paths) and all(r["decisions"]==3001 for r in rows),"Incomplete own-half matches")
        report=comparison(rows)
        save(OUT/(group+"-scorecard.json"),report)
        print(group,report["totals"],report["passed"],flush=True)
        passed &= report["passed"]
    save(OUT/"decision.json",dict(advance=passed,played=True))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        play(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
