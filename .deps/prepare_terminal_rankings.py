"""Attach live field descriptions to paired, final-whistle outcomes from earlier simulator branches."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate_inkling import SCENARIO, simulator_slot
from football_loop import football,state
from live_field_context import describe
from demonstration_context import measurements
from match_store import load_match,save
from phase_controls import native_controls
from player_context import ACTION_KEYS

RUN=ROOT/"runs/tinker-imitation/action-rank"
SOURCE=ROOT/"runs/reliability/terminal-outcomes"


def collect(seed):
    folder=ROOT/("runs/tinker-football/base" if seed>=1701 else "runs/reliability/pressure-controls/central-clearance")
    path=RUN/f"seed-{seed}.json"
    if path.exists():
        return
    trace=load_match(folder/f"match-{seed}.json")
    old=json.loads((SOURCE/f"seed-{seed}.json").read_text())
    starts={r["frame"]:r for r in old["examples"]}
    cfg=dict(trace["features"],live_field=True)
    action_set,indices,_=native_controls(True,False,False)
    rows=[];history=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":action_set,
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            obs=env.reset()[0]
            for row in trace["decisions"]:
                tick=row["frame"]
                if tick in starts:
                    s=state(obs,12,cfg)
                    assert {k:s[k] for k in row["state"]}==row["state"]
                    e=starts[tick]; assert e["final_scores"][row["reply"]]==trace["score"]
                    outcomes={k:v for k,v in e["final_scores"].items() if k in ACTION_KEYS}
                    if len(outcomes)>=2:
                        rows.append(dict(seed=seed,frame=tick,text=describe(measurements(s,history)),
                                         current_score=s["score"],final_scores=outcomes))
                for j in (0,1):
                    # The live-field history uses only recent keys and the score.
                    history=(history+[dict(state=dict(score=list(map(int,obs["score"]))),reply=row["reply"] if j==0 else "5")])[-4:]
                    batch,_,done,_=env.step(indices[row["action"]] if j==0 else 0)
                    obs=batch[0]
                    if done:break
            assert done and list(obs["score"])==trace["score"]
        finally:
            env.close()
    save(path,rows)


if __name__=="__main__":
    RUN.mkdir(exist_ok=True)
    splits={"training":list(range(42,70)),"validation":list(range(1701,1721))}
    save(RUN/"design.json",dict(**splits,utility="final goals scored minus final goals conceded",
        continuation="original frozen Inkling tactics; two native ticks per decision",
        prompt="current live field description only; all 19 standard buttons available",
        excluded="pressure-button comparisons, ties in goal difference"))
    with ProcessPoolExecutor(max_workers=5) as pool:
        list(pool.map(collect,splits["training"]+splits["validation"]))
    for name,seeds in splits.items():
        rows=[r for s in seeds for r in json.loads((RUN/f"seed-{s}.json").read_text())]
        pairs=sum(a-b!=c-d for r in rows for (a,b),(c,d) in combinations(r["final_scores"].values(),2))
        print(name,len(rows),"positions",pairs,"strict preferences",flush=True)
