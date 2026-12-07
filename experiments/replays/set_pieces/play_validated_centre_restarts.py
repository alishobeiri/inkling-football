"""Play any qualified first-touch briefing through the full match on paired Hard kickoffs."""
from pathlib import Path
from shutil import copyfile
from time import sleep
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from hard_eval_metrics import comparison
from hard_evals import CACHE,TRIALS,check,identity,play_block,put_profile,read,reserve,signature
from learn_the_first_touch_after_kickoff import OUT as BANK, choices, restart
from match_store import save
from outlet_pass_intent import pair
from replay_box_entry_choices import PARENT, fixtures
from show_kickoff_returns_to_inkling import OUT as HOSTED, SYSTEM, menus
from test_counterattack_outlet_context import cached_player
from test_kicks_while_running_at_our_goal import engine


OUT=BANK/"full-matches"


def player(config):
    memory={}
    def choose_action(s,usual,choose,**unused):
        tick=3001-s["steps_left"]
        kind=restart(memory,tick,s)
        plan=config["options"].get(kind)
        if not plan:
            return usual,None
        alt=choices(s,usual)[plan]
        if alt==usual:
            return usual,None
        train=config["training"][kind]
        _,text=menus(s,kind,usual,alt,plan,{usual:train["usual"],alt:train[plan]})
        selected=choose(pair(SYSTEM,text))
        check(selected in (usual,alt),"Unexpected centre restart choice")
        return selected,dict(type=kind,option=plan,alternative=alt,message=text,answer=selected)
    return choose_action


def play(paths,group):
    cache=cached_player(paths[0].parent)
    try:
        results=collect(paths,group,cache,OUT,__file__)
    finally:
        cache.db.close()
        for c in cache.specialists.values():
            c.db.close()
    check(len(results)==len(paths) and all(r["decisions"]==3001 for r in results),"Incomplete full-time comparison")
    result=comparison(results)
    save(OUT/(group+"-scorecard.json"),result)
    print(group,result["totals"],result["passed"],flush=True)
    return result


def confirmation(groups,config):
    trial=TRIALS/"centre-restart-first-touch-v1"
    current=PARENT/"players/current"
    put_profile(current,trial/"players/current")
    contender=trial/"players/challenger"
    contender.mkdir(parents=True,exist_ok=True)
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        if not (contender/name).exists():
            copyfile(current/name,contender/name)
        check(signature(contender/name)==signature(current/name),"Different base policy")
    frozen_json(contender/"features.json",dict(read(current/"features.json"),centre_restart_first_touch=config))
    blocks=reserve(trial)["confirmation"]
    paths=[]
    for i,seeds in enumerate(blocks,1):
        folder=trial/f"confirmation-{i}/current"
        play_block(current,folder,seeds,CACHE)
        paths.extend(folder/f"match-{seed}.json" for seed in seeds)
    prior={p.stem for ps in groups.values() for p in ps}
    check(prior.isdisjoint(p.stem for p in paths),"Confirmation overlaps development")
    return play(paths,"confirmation")


def main():
    groups=fixtures()
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),runner=signature(Path(engine.__code__.co_filename)),
        source=identity(PARENT/"players/current"),hosted=signature(HOSTED/"design.json"),
        method="Run only if the two held 15-second responsive tests qualify. From kickoff through the final whistle, "
        "show exactly the frozen two-button prompt at every qualified restart. Replay the original match, sample "
        "subsequent actions from the live incumbent, and reproduce the candidate's entire native state trajectory. "
        "Compare wins, clean wins, goals conceded and goal difference on all 40 public, then 60 separate Hard games. "
        "If both pass, reserve and play 40 fresh paired kickoffs for this exact profile."))
    while not (HOSTED/"decision.json").is_file():
        sleep(4)
    if not read(HOSTED/"decision.json")["advance"]:
        save(OUT/"decision.json",dict(advance=False,stopped_at="kickoff replay evaluation"))
        return
    config=dict(options=read(BANK/"selection.json")["qualified"],training=read(BANK/"train-result.json")["types"],
                system=SYSTEM,context=signature(Path(menus.__code__.co_filename)),
                trigger=signature(Path(restart.__code__.co_filename)))
    frozen_json(OUT/"player.json",config)
    for group in ("public","archived"):
        if not play(groups[group],group)["passed"]:
            save(OUT/"decision.json",dict(advance=False,stopped_at=group))
            return
    result=confirmation(groups,config)
    save(OUT/"decision.json",dict(advance=result["passed"],stopped_at="confirmation"))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        choose=player(read(OUT/"player.json"))
        engine(Path(sys.argv[2]),sys.argv[3],output=OUT,select_kick=choose,full_match=True,eligible=lambda s,k:True)
    else:
        main()
