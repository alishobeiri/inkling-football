"""Measure a published football policy under single-player control before using it to teach Inkling."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import base64
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / ".deps/grf-marl-reference/light_malib/model/gr_football/tizero"
sys.path[:0] = [str(ROOT),str(MODEL_DIR)]
from match_store import save

NATIVE_ATTACK = "--native-attack" in sys.argv
ATTACK = "--attack" in sys.argv or NATIVE_ATTACK
DEST = ROOT / "runs/training-reference" / ("tizero-native-attack" if NATIVE_ATTACK else "tizero-attack" if ATTACK else "tizero-medium")
REFERENCE = ROOT / "runs/reliability/pressure-controls/central-clearance"
SEEDS = list(range(1701,1721) if ATTACK else range(42,50))


def engine(seed):
    from evaluate_inkling import SCENARIO, simulator_slot
    from football_loop import football, state
    from player_context import messages_at
    from pressure_controls import keys_for, native_controls
    from tartrl_utils import tartrl_obs_deal
    name, indices, _ = native_controls(ATTACK)
    actions = {key:indices[action] for key,action in keys_for(ATTACK).items()}
    features = json.loads((REFERENCE/"features.json").read_text())
    single = dict(view=12,features=features,system_prompt=(REFERENCE/"player.txt").read_text(),decisions=[{}])
    def reference(obs):
        encoded = tartrl_obs_deal(dict(obs,sticky_actions=obs["sticky_actions"][:10]))
        vector = np.concatenate((np.ravel(encoded["obs"]), np.ravel(encoded["available_action"]),
                                 [obs["active"],obs["sticky_actions"][8]])).astype("<f4")
        print("T"+base64.b64encode(vector.tobytes()).decode("ascii"),flush=True)
        action = int(sys.stdin.readline())
        if not 0 <= action < 19:
            raise ValueError("Unknown reference action")
        return action
    with simulator_slot():
        env = football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":name,
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            obs = env.reset()[0]
            counts = Counter()
            teacher_decisions = ticks = 0
            done = False
            while not done:
                owns = obs["ball_owned_team"]==0 and obs["ball_owned_player"]==obs["active"]
                teacher_turn = not ATTACK or owns and obs["active"]!=0 and obs["game_mode"]==0
                if teacher_turn or NATIVE_ATTACK:
                    ref_action = reference(obs)
                if teacher_turn:
                    action = ref_action
                    teacher_decisions += 1
                else:
                    single["decisions"][0]["state"] = state(obs,12,features)
                    instruction, request = messages_at(single,0)
                    print("I"+json.dumps([instruction["content"],request["content"]]),flush=True)
                    action = actions[sys.stdin.readline().strip()]
                counts[action] += 1
                observations, _, done, _ = env.step(action)
                ticks += 1
                if ATTACK and not done and not (NATIVE_ATTACK and teacher_turn):
                    if NATIVE_ATTACK:
                        reference(observations[0])
                    observations, _, done, _ = env.step(0)
                    ticks += 1
                obs = observations[0]
            assert ticks == 3001
            if not NATIVE_ATTACK:
                assert sum(counts.values()) == (1501 if ATTACK else 3001)
            save(DEST/f"seed-{seed}.json",dict(seed=seed,score=list(map(int,obs["score"])),
                 frames=ticks,actions=dict(counts),teacher_decisions=teacher_decisions,difficulty="medium",
                 policy="TiZero attack with frozen Inkling in other phases" if ATTACK else "TiZero reference"))
        finally:
            env.close()


def play(seed):
    import torch
    from tartrl_policy import PolicyNetwork
    path = DEST/f"seed-{seed}.json"
    if not path.exists():
        model = PolicyNetwork()
        model.load_state_dict(torch.load(MODEL_DIR/"actor.pt",map_location="cpu",weights_only=True))
        model.eval()
        hidden = np.zeros((11,1,1,512),dtype=np.float32)
        cache = None
        if ATTACK:
            from evaluate_inkling import DecisionCache
            cache = DecisionCache(ROOT/"runs/reliability/v03/hosted-actions.sqlite",(REFERENCE/"player.txt").read_text())
        cmd = [str(ROOT/".football/bin/python"),__file__,"--engine",str(seed)]
        with subprocess.Popen(cmd+(["--native-attack"] if NATIVE_ATTACK else ["--attack"] if ATTACK else []),
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1) as env:
            try:
                with torch.inference_mode():
                    for line in env.stdout:
                        if line.startswith("I"):
                            instruction, observation = json.loads(line[1:])
                            env.stdin.write(cache.choose(observation,instruction)+"\n")
                            env.stdin.flush()
                            continue
                        if not line.startswith("T"):
                            raise ValueError("Unexpected reference policy request")
                        v = np.frombuffer(base64.b64decode(line[1:]),dtype="<f4").copy()
                        if v.shape != (351,):
                            raise ValueError(f"Unexpected observation shape {v.shape}")
                        active = int(v[-2])
                        available = np.zeros((1,20),dtype=np.float32)
                        available[0,:19] = v[330:349]
                        action, h = model(v[None,:330],hidden[active],available_actions=available,deterministic=True)
                        k = int(action.item())
                        if k==17 and v[-1]:
                            k=15
                        hidden[active] = h.numpy()
                        env.stdin.write(f"{k}\n")
                        env.stdin.flush()
                if env.wait():
                    raise RuntimeError(f"Reference engine failed for {seed}")
            finally:
                if env.poll() is None:
                    env.terminate()
                if cache:
                    cache.db.close()
    print("Reference only", seed, json.loads(path.read_text())["score"], flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        engine(int(sys.argv[2]))
    else:
        import torch
        # Load the native environment's real Gym spaces without its Python-3.11 plugin registry.
        from types import ModuleType
        gym_dir = next((ROOT/".football/lib").glob("python*/site-packages/gym"))
        gym = ModuleType("gym")
        gym.__path__ = [str(gym_dir)]
        sys.modules["gym"] = gym
        import gym.spaces
        torch.set_num_threads(1)
        DEST.mkdir(exist_ok=True,parents=True)
        save(DEST/"design.json",dict(seeds=SEEDS,opponent="medium",action_interval="1 for teacher, 2 for Inkling" if NATIVE_ATTACK else 2 if ATTACK else 1,
             controlled_players=1,hidden_state="separate recurrent memory per active shirt",
             reference_observes_every_native_tick=NATIVE_ATTACK or not ATTACK,
             teacher_phase="outfield ball carrier in open play" if ATTACK else "all decisions",
             source="https://github.com/jidiai/GRF_MARL/tree/6cf67a509dc204f5f413adaa57619652580c80f1/light_malib/model/gr_football/tizero",
             purpose="Teacher suitability only. These scores are never counted as Inkling wins."))
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(play,SEEDS))
