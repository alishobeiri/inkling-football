"""Measure the existing demonstration teacher on the same hard opponents as Inkling."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from compare_clean_defenses import frozen_json
from evaluate_tamakeri import evaluate
from fit_crowded_regain_warning import LEDGER
from match_analysis import score_totals
from match_store import save
from play_closing_motion import OUT as GAMES
from play_crowded_warning import read
OUT=LEDGER/"demonstration-reference-hard"
def main():
    OUT.mkdir(exist_ok=True);group="screen-1";seeds=read(GAMES/"design.json")["cohorts"]["screen"][0]
    frozen_json(OUT/"design.json",dict(seeds=seeds,scenario="11_vs_11_hard_stochastic",method="Benchmark the local frozen TamakEriFever 1679 teacher on the same twenty hard seeds as the selected Inkling player. The teacher uses its original nineteen buttons. Its results are reported as an external policy and excluded from Inkling win rates. Independently replay its native actions to verify the full-time score."))
    with ProcessPoolExecutor(3) as pool:list(pool.map(partial(evaluate,output=OUT,difficulty="hard"),seeds))
    import subprocess
    from qualify_inkling import ROOT
    subprocess.run([str(ROOT/".football/bin/python"),__file__,"--verify"],check=True)
    base=read(GAMES/group/"current/summary.json")["scores"];ref=[read(OUT/f"seed-{s}.json")["score"] for s in seeds]
    save(OUT/"report.json",dict(seeds=seeds,inkling=score_totals(base),reference=score_totals(ref),pairs=list(zip(base,ref))))
    print("Hard reference",score_totals(ref),"Inkling",score_totals(base),flush=True)
def verify(seed):
    from evaluate_inkling import simulator_slot,DIFFICULTIES
    from football_loop import football
    from collections import Counter
    record=read(OUT/f"seed-{seed}.json");counts=Counter()
    assert record["difficulty"]=="hard" and record["frames"]==len(record["actions"])==3001
    with simulator_slot():
        env=football.create_environment(env_name=DIFFICULTIES["hard"],representation="raw",other_config_options=dict(game_engine_random_seed=seed,episode_number=seed%2,action_set="default",render_resolution_x=960,render_resolution_y=540))
        try:
            obs=env.reset()[0]
            for i,a in enumerate(record["actions"]):
                if obs["game_mode"]==0 and obs["ball_owned_team"]==0 and obs["active"]==obs["ball_owned_player"] and obs["active"]>0 and obs["ball"][0]<0:
                    counts.update([str(a)])
                batch,_,done,_=env.step(a);obs=batch[0];assert done==(i==3000)
            assert list(obs["score"])==record["score"]
        finally:env.close()
    return dict(seed=seed,verified=3001,score=record["score"],carrying=counts)
if __name__=="__main__":
    import sys
    if sys.argv[1:2]==["--verify"]:
        seeds=read(OUT/"design.json")["seeds"]
        with ProcessPoolExecutor(3) as pool:save(OUT/"verified.json",list(pool.map(verify,seeds)))
    else:main()
