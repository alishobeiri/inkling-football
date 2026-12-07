"""Replay a candidate teacher and measure which of its buttons Inkling's current menus offer."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate_inkling import SCENARIO, simulator_slot
from football_loop import football, state
from match_analysis import score_totals, goal_rates
from match_store import save
from player_context import ACTION_KEYS, messages_at
from terminal_outcomes import MENU_KEY

SOURCE = ROOT/"runs/training-reference/tamakeri-medium"
BASE = ROOT/"runs/reliability/pressure-controls/central-clearance"
DESIGN = list(range(3101,3109))


def analyze(path, menus):
    data = json.loads(path.read_text())
    seed = data["seed"]
    row = {}
    game = dict(view=12,features=json.loads((BASE/"features.json").read_text()),
                system_prompt=(BASE/"player.txt").read_text(),decisions=[row])
    groups = defaultdict(Counter)
    with simulator_slot():
        env = football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            raw = env.reset()[0]
            for tick,action in enumerate(data["actions"]):
                s = state(raw,12)
                row.update(state=s,frame=tick)
                system,request = messages_at(game,0)
                menu = request["content"]
                key = ACTION_KEYS[action]
                side,owner = s["possession"]
                phase = ("restart" if s["mode"]!="normal" else "loose" if side==-1 else "defend" if side==1
                         else "carry" if owner==s["active"] else "support")
                offered = key in MENU_KEY.findall(menu)
                groups[phase].update(ticks=1,offered=int(offered))
                if not offered:
                    groups[phase]["missing_"+key] += 1
                if phase=="carry" and key=="r" and "sprint" not in s["sticky"]:
                    groups[phase]["start_sprint"] += 1
                    groups[phase]["start_sprint_offered"] += int(offered)
                if phase=="carry" and key in ("h","p","l","s") and (tick==0 or data["actions"][tick-1]!=action):
                    groups[phase]["start_"+key] += 1
                    groups[phase]["start_offered_"+key] += int(offered)
                menus[(system["content"],menu,phase)][key] += 1
                batch,_,done,_ = env.step(action)
                raw = batch[0]
                assert done == (tick==3000)
            assert list(raw["score"])==data["score"]
        finally:
            env.close()
    return dict(seed=seed,score=data["score"],phases=groups)


if __name__=="__main__":
    menus = defaultdict(Counter)
    references = []
    games = []
    for seed in DESIGN:
        games.append(analyze(SOURCE/f"seed-{seed}.json", menus))
        reference = ROOT/f"runs/reliability/pressure-replays/training-reference/progress-{seed}.json"
        report = json.loads(reference.read_text())
        assert report["finished"] and report["frame"]==3001
        references.append(report["score"])
    teacher = score_totals([g["score"] for g in games])
    baseline = score_totals(references)
    save(SOURCE/"comparison.json",dict(difficulty="medium",seeds=DESIGN,teacher={**teacher,**goal_rates(teacher)},
                                        inkling={**baseline,**goal_rates(baseline)},games=games))
    save(SOURCE/"action-coverage.json",[
        dict(system=system,menu=menu,phase=phase,counts=counts) for (system,menu,phase),counts in sorted(menus.items())])
    print("Reference",teacher,"Inkling",baseline)
