"""Re-run the local recorded match and check every saved state, action prompt, and video length."""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from football_loop import state
from gfootball import env as football
from match_store import digest, load_match
from player_context import ACTIONS, KEY_TO_ACTION, messages_at

run = Path(sys.argv[1])
config = json.loads((run / "config.json").read_text())
game = load_match(run / "round-01/match-01.json")
ledger = [json.loads(s) for s in (run / "decisions.jsonl").read_text().splitlines()]
ledger = [record for record in ledger if record["frame"] < game["frames"]]
assert len(ledger) == len(game["decisions"])
env = football.create_environment(env_name=config["scenario"], representation="raw", render=True,
    other_config_options={"game_engine_random_seed": game["seed"], "episode_number": game["seed"] % 2,
                          "render_resolution_x": 960, "render_resolution_y": 540})
try:
    obs = env.reset()[0]
    assert len(obs["left_team"]) == len(obs["right_team"]) == 11
    tick, done, goals = 0, False, []
    for i, (record, decision) in enumerate(zip(ledger, game["decisions"], strict=True)):
        if tick != decision["frame"] or tick != record["frame"] or state(obs, game["view"]) != decision["state"]:
            raise RuntimeError(f"Game state mismatch on replay at step {tick}")
        prompt = json.dumps(messages_at(game, i), ensure_ascii=False, separators=(",", ":"))
        assert digest(prompt) == record["prompt"] and decision["action"] == KEY_TO_ACTION[record["key"]]
        assert decision.get("reply", decision["action"]) == record["key"]
        for j in range(min(config["interval"], game["frames"] - tick)):
            assert not done
            new, _, done, _ = env.step(ACTIONS.index(decision["action"]) if j == 0 else 0)
            tick += 1
            if list(new[0]["score"]) != list(obs["score"]):
                goals.append((tick, list(map(int, new[0]["score"]))))
            obs = new[0]
            if done:
                break
    assert bool(done) == game["finished"] and tick == game["frames"]
    assert state(obs, game["view"]) == game["final_state"] and list(obs["score"]) == game["score"]
finally:
    env.close()
probe = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
    "-show_entries", "stream=codec_name,width,height,nb_read_frames,avg_frame_rate,duration", "-of", "json",
    str(run / "gameplay.mp4")])
stream = json.loads(probe)["streams"][0]
hold = 11 if game.get("segment") else 10
assert (stream["codec_name"], stream["width"], stream["height"], stream["avg_frame_rate"]) == ("h264", 960, 604, "10/1")
assert int(stream["nb_read_frames"]) == tick + hold
print(json.dumps(dict(score=game["score"], goals=goals, simulator_steps=tick, verified_decisions=len(ledger),
                      actions=dict(Counter(x["action"] for x in ledger)), video=stream), indent=2))
