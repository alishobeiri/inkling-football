"""Confirm one corner tactic on archived starts with the tuned Inkling continuing every branch."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from corner_defense import proposal
from demonstration_scout import messages
from evaluate_inkling import SCENARIO, simulator_slot
from football_loop import football, state
from match_store import load_match, save
from phase_controls import keys_for, native_controls, options
from sampling_protocol import policy_id

PAIR = ROOT / "runs/tinker-imitation/goal-tuned-pair-distillation"
BASE = PAIR.parent / "scout-corrected-goal-search"
OUT = PAIR / "corner-confirmation"
SOURCES = [BASE, BASE/"coached-keeper", BASE/"first-touch-wide-clearance", BASE.parent/"scout-corrected/all",
           BASE.parent/"scout-corrected/coached-keeper", PAIR/"trained", PAIR/"untuned"]
HORIZON = 100
SEEDS = [*range(42, 70), *range(1701, 1721)]


def play(seed):
    path = OUT / f"seed-{seed}.json"
    if path.exists():
        return
    ranked = json.loads((PAIR/"phase-context-search/ranked-responses.json").read_text())
    assert ranked["policy"] == policy_id((PAIR/"sampler-checkpoint.txt").read_text().strip(), ranked["system"])
    game = dict(view=12, system_prompt=ranked["system"], features=json.loads((BASE/"features.json").read_text()))
    cases, seen = [], set()
    for source in SOURCES:
        trace = source / f"match-{seed}.json"
        if not trace.is_file():
            continue
        archived = load_match(trace)
        rows = archived["decisions"]
        if len(rows) != 3001 or archived["frames"] != 3001 or not archived["finished"]:
            continue
        starts = []
        for i in range(1, len(rows)-HORIZON):
            s = rows[i]["state"]
            if s["mode"]=="corner" and rows[i-1]["state"]["mode"]!="corner" and s["ball"][0]<0:
                identity = (i, json.dumps(s, sort_keys=True))
                if identity not in seen:
                    seen.add(identity); starts.append(i)
                if len(starts)+len(cases)>=4:
                    break
        if not starts:
            continue
        cfg = archived["features"]
        native, indices, _ = native_controls(*options(cfg))
        keys = keys_for(*options(cfg))
        with simulator_slot():
            env = football.create_environment(env_name=SCENARIO, representation="raw", other_config_options={
                "game_engine_random_seed":seed, "episode_number":seed%2, "action_set":native,
                "render_resolution_x":960, "render_resolution_y":540})
            try:
                obs = env.reset()[0]
                for i in range(starts[-1]+1):
                    if i in starts:
                        assert state(obs, 12, cfg) == rows[i]["state"]
                        snap = env.get_state()
                        outcomes = {}
                        for variant in ("base", "meet_delivery"):
                            env.set_state(snap)
                            s = rows[i]["state"]
                            h = rows[max(0, i-4):i]
                            press = True
                            recovery = None
                            for j in range(HORIZON):
                                press &= (j<30 and s["mode"] in ("corner","normal") and s["ball"][0]<-.61
                                          and s["possession"][0]!=0 and s["score"]==rows[i]["state"]["score"])
                                override = None
                                if press and variant=="meet_delivery" and s["active"]!=0:
                                    override = proposal(s, variant, 1 if rows[i]["state"]["ball"][1]>0 else -1)
                                game["decisions"] = h+[dict(state=s)]
                                key = override or ranked["keys"][messages(game, len(h))[-1]["content"]]
                                new, _, done, _ = env.step(indices[keys[key]])
                                assert not done
                                h = (h+[dict(state=dict(score=s["score"]), reply=key)])[-4:]
                                s = state(new[0], 12, cfg)
                                if recovery is None and s["possession"][0]==0:
                                    recovery = j+1
                            outcomes[variant] = dict(score=s["score"], recovery_tick=recovery)
                        env.set_state(snap)
                        cases.append(dict(frame=i, source=str(source.relative_to(ROOT)), score=rows[i]["state"]["score"], outcomes=outcomes))
                    batch, _, done, _ = env.step(indices[rows[i]["action"]])
                    assert not done
                    obs = batch[0]
            finally:
                env.close()
        if len(cases)>=4:
            break
    save(path, dict(seed=seed, cases=cases, policy=ranked["policy"]))
    print(seed, len(cases), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    save(OUT/"design.json", dict(seeds=SEEDS, variant="meet_delivery", baseline="frozen tuned ranked Inkling",
         sources=[str(s.relative_to(ROOT)) for s in SOURCES], horizon=HORIZON,
         selection="First four unique opponent corners per seed across the listed sources. Select before looking at the result. Replay and verify the native state at each corner."))
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(play, SEEDS))
    cases = [c for n in SEEDS for c in json.loads((OUT/f"seed-{n}.json").read_text())["cases"]]
    report = {}
    for name in ("base","meet_delivery"):
        report[name] = dict(corners=len(cases),goals_against=sum(c["outcomes"][name]["score"][1]-c["score"][1] for c in cases),
            goals_for=sum(c["outcomes"][name]["score"][0]-c["score"][0] for c in cases),
            recoveries=sum(c["outcomes"][name]["recovery_tick"] is not None for c in cases))
    save(OUT/"results.json", report)
    print(report, flush=True)
