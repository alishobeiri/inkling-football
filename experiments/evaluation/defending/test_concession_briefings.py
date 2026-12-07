"""Test whether a calibrated threat forecast identifies when Inkling benefits from defensive field detail."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from concession_risk import messages as risk_messages
from demonstration_scout import messages as usual
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_analysis import score_totals
from match_store import save
from player_context import ACTION_KEYS
from search_phase_context import setup

RUN=ROOT/"runs/tinker-imitation";OUT=RUN/"concession-risk"
SPATIAL=RUN/"spatial-scout"
VARIANTS={"original":("",None),"field-top20":("field","0.8"),"field-top4":("field","0.96"),
          "players-top20":("players","0.8"),"players-top4":("players","0.96")}

def briefing(key):
    game,answer=setup(0)
    fs=game["features"]
    phase=fs.pop("field_context_phases")
    kind,cut=VARIANTS[key]
    if cut:
        info=json.loads((OUT/"model.json").read_text())
        fs["concession_risk"]=dict(path=info["path"],sha256=info["sha256"],threshold=info["thresholds"][cut],
            mode=kind,geometry_system=phase["geometry_system"],spatial=json.loads((SPATIAL/"model.json").read_text()))
    return game,answer


def simulate(seed,cfg,answer,describe,history_steps=4):
    h=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            raw=env.reset()[0]
            for tick in range(3001):
                s=state(raw,12,cfg["features"])
                cfg["decisions"]=h+[dict(state=s)]
                pair=describe(cfg,len(h))
                k=answer[pair[0]["content"]][pair[-1]["content"]]
                h=(h+[dict(state=s,reply=k)])[-history_steps:]
                batch,_,done,_=env.step(ACTION_KEYS.index(k));raw=batch[0]
                assert done==(tick==3000)
        finally:
            env.close()
    return list(map(int,raw["score"]))


def play(job):
    seed,key=job
    target=OUT/key/f"seed-{seed}.json"
    if target.is_file():
        return json.loads(target.read_text())["score"]
    cfg,answer=briefing(key)
    score=simulate(seed,cfg,answer,usual if key=="original" else risk_messages)
    save(target,dict(seed=seed,score=score,frames=3001))
    return score


if __name__=="__main__":
    deadline=time.monotonic()+7200
    while not (OUT/"held-out.json").exists():
        if time.monotonic()>deadline:raise TimeoutError("Risk estimator unfinished")
        time.sleep(3)
    report=json.loads((OUT/"held-out.json").read_text())
    if report["field"]["average_precision"]<=report["geometry"]["average_precision"]:
        print("Field forecast did not improve held-out precision over ball location. No change.",flush=True)
        sys.exit()
    screen=list(range(6601,6621));confirmation=list(range(6621,6661))
    save(OUT/"match-design.json",dict(screen=screen,confirmation=confirmation,variants=VARIANTS,
         assessment="Use the exact hosted reply to the given field description from the identical frozen checkpoint. Rank variants by clean wins, then fewer goals against, wins, and goals scored. Test the chosen format on forty other matches."))
    variants=list(VARIANTS)
    for v in variants:(OUT/v).mkdir(exist_ok=True)
    def quality(t):return t["clean_wins"],-t["goals_against"],t["wins"],t["goals_for"]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for label,seeds in (("screen",screen),("confirmation",confirmation)):
            jobs=[(s,k) for s in seeds for k in variants]
            data=list(pool.map(play,jobs))
            result={k:score_totals([v for (_,name),v in zip(jobs,data) if k==name]) for k in variants}
            save(OUT/f"{label}.json",result)
            print(label,result,flush=True)
            if label=="screen":
                best=max(variants[1:],key=lambda k:quality(result[k]))
                variants=["original",best]
    if quality(result[best])>quality(result["original"]):
        cfg,_=briefing(best)
        folder=OUT/"frozen";folder.mkdir(exist_ok=True)
        save(folder/"features.json",cfg["features"])
        shutil.copyfile(RUN/"scout-corrected-goal-search/tactics.txt",folder/"tactics.txt")
        shutil.copyfile(RUN/"goal-tuned-pair-distillation/sampler-checkpoint.txt",folder/"sampler-checkpoint.txt")
