"""Run the project's local match loop with resumable action logging and a live video feed."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import football_loop as loop
from match_store import load_match, save, write_match
from player_context import ACTIONS, KEY_TO_ACTION, TABLE_VIEW, REACTIVE_VIEW


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--hosted", action="store_true")
    parser.add_argument("--tactics-file", type=Path)
    parser.add_argument("--twenty-minutes", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    folder = run / "round-01"
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(rounds=1, matches=1, scenario="11_vs_11_stochastic", max_frames=10000,
                  interval=8, seed=42, player="local", model=None,
                  player_view=TABLE_VIEW, initial_tactics=loop.INITIAL)
    if args.twenty_minutes:
        config.update(max_frames=668, evaluation_in_game_minutes=20, player_view=REACTIVE_VIEW)
    config_path = run / "config.json"
    if args.tactics_file:
        config['initial_tactics']=args.tactics_file.read_text().strip()
    handoff_path=run/'handoff.json'
    handoff=json.loads(handoff_path.read_text()) if handoff_path.exists() else None
    if args.hosted:
        config.update(player='tinker', model=loop.INKLING)
        if handoff:
            config.update(opening_player='local',local_decisions=handoff['local_decisions'])
    if config_path.exists():
        old=json.loads(config_path.read_text())
        if any(old[k]!=config[k] for k in old if k not in ('player','model')):
            raise ValueError("Run settings differ from existing run")
    save(config_path, config)
    path = folder / "match-01.json"
    journal = run / "decisions.jsonl"
    history = []
    if journal.exists():
        with journal.open("rb+") as handle:
            while line := handle.readline():
                if not line.endswith(b"\n"):
                    handle.truncate(handle.tell() - len(line))
                    break
                history.append(json.loads(line))
    number = 0
    clock = 0
    previous_score = [0, 0]
    last_action = "ready"
    latest_observation = None
    fragment = run / "gameplay-in-progress.mp4"
    output = run / "gameplay.mp4"
    if output.exists() and path.exists():
        print("Completed recording already exists", flush=True)
        return
    make_env = loop.football.create_environment
    infer = loop.choose_action
    client = None
    first_hosted = json.loads((run/'hosted-next.json').read_text()) if args.hosted and handoff else None
    def hosted(messages, digest, tick):
        nonlocal client
        if first_hosted and first_hosted['frame']==tick:
            assert first_hosted['prompt']==digest
            return first_hosted
        if client is None or client.poll() is not None:
            client=subprocess.Popen([str(ROOT/'.training/bin/python'),'-u',str(ROOT/'.deps/hosted_inkling_action.py')],
                                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        client.stdin.write(json.dumps(dict(frame=tick,prompt=digest,messages=messages),separators=(',',':'))+'\n')
        client.stdin.flush()
        result=client.stdout.readline()
        if not result:
            client.wait()
            raise RuntimeError(f'Hosted sampling client exited {client.returncode}')
        out=json.loads(result)
        assert (out['frame'],out['prompt'],out['model'])==(tick,digest,loop.INKLING)
        return out
    output_cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                  "-pix_fmt", "rgb24", "-s", "960x604", "-r", "10", "-i", "pipe:0",
                  "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-threads", "3",
                  "-pix_fmt", "yuv420p", "-g", "10", "-r", "10", "-flush_packets", "1",
                  "-movflags", "+frag_keyframe+empty_moov+default_base_moof", str(fragment)]
    with subprocess.Popen(output_cmd, stdin=subprocess.PIPE) as encoder, journal.open("a", buffering=1) as ledger:
        def frame(obs, final=False):
            nonlocal last_action
            rgb = np.ascontiguousarray(obs["frame"])
            img = cv2.copyMakeBorder(rgb, 0,64,0,0, cv2.BORDER_CONSTANT, value=(22,28,34))
            cv2.putText(img, "Inkling 2 Mini  /  11 vs 11", (18,566), cv2.FONT_HERSHEY_SIMPLEX,
                        .7, (248,248,248), 1,cv2.LINE_AA)
            caption = ("20-minute cutoff" if args.twenty_minutes else "Full time") if final else f"Last decision: {last_action}   |   Active: #{int(obs['active'])}"
            cv2.putText(img, caption, (18,591), cv2.FONT_HERSHEY_SIMPLEX,.53,
                        (207,219,226),1,cv2.LINE_AA)
            score = f"Inkling  {int(obs['score'][0])} - {int(obs['score'][1])}  CPU"
            cv2.putText(img,score,(710,578),cv2.FONT_HERSHEY_SIMPLEX,.7,(172,235,195),1,cv2.LINE_AA)
            data=img.tobytes()
            for _ in range((11 if args.twenty_minutes else 10) if final else 1):
                encoder.stdin.write(data)

        class Capture:
            def __init__(self,*pos,**kw):
                kw["render"]=True
                kw["other_config_options"].update(render_resolution_x=960,render_resolution_y=540)
                self.env=make_env(*pos,**kw)
            def reset(self):
                nonlocal latest_observation
                observations=self.env.reset()
                latest_observation=observations[0]
                return observations
            def step(self,action):
                nonlocal clock, latest_observation, previous_score
                frame(latest_observation)
                obs,reward,done,info=self.env.step(action)
                clock+=1
                latest_observation=obs[0]
                score=list(map(int,latest_observation["score"]))
                if score != previous_score:
                    print(f"Goal at step {clock}: {score}",flush=True)
                    previous_score=score
                if done or clock==config["max_frames"]:
                    frame(latest_observation,final=True)
                return obs,reward,done,info
            def close(self):
                self.env.close()

        def choose(opts,messages):
            nonlocal number, last_action
            key=hashlib.sha256(json.dumps(messages,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
            if number<len(history):
                record=history[number]
                if (record["frame"],record["prompt"]) != (clock,key):
                    raise ValueError(f"Resume state mismatch at decision {number+1}")
                answer=record["key"]
            else:
                for attempt in range(4):
                    try:
                        if args.hosted:
                            remote=hosted(messages,key,clock)
                            answer=remote['key']
                        else:
                            answer=infer(opts,messages)
                        break
                    except (OSError,RuntimeError):
                        if attempt==3:
                            raise
                        time.sleep(5*(attempt+1))
                if answer not in KEY_TO_ACTION:
                    raise ValueError(f"Unexpected local action at step {clock}: {answer!r}")
                record=dict(frame=clock,prompt=key,key=answer,action=KEY_TO_ACTION[answer],
                            active=int(latest_observation["active"]),score=list(map(int,latest_observation["score"])),
                            steps_left=int(latest_observation["steps_left"]))
                if args.hosted:
                    record.update(player='tinker',model=loop.INKLING,seconds=remote['seconds'])
                ledger.write(json.dumps(record,separators=(",",":"))+"\n")
                ledger.flush()
                os.fsync(ledger.fileno())
            number+=1
            last_action=KEY_TO_ACTION[answer]
            if number==1 or number%10==0:
                print(f"Decision {number}, step {clock}, {record['steps_left']} left, score {record['score']}, {last_action}",flush=True)
            return answer

        loop.football.create_environment=Capture
        loop.choose_action=choose
        opts=SimpleNamespace(**config,view=config["player_view"])
        try:
            game=loop.play(opts,42,config["initial_tactics"])
            if args.twenty_minutes:
                assert game["frames"]==config["max_frames"]
                game.update(segment="opening 20 in-game minutes")
            elif not game["finished"]:
                raise ValueError("Match did not reach full time")
            if args.hosted:
                game.update(player="tinker",model=loop.INKLING)
                if handoff:
                    game.update(opening_player="local",local_decisions=handoff["local_decisions"])
            write_match(path,game)
        finally:
            if client is not None:
                client.stdin.close()
                client.wait(timeout=30)
            encoder.stdin.close()
    if encoder.returncode:
        raise RuntimeError(f"Video encoder exited {encoder.returncode}")
    tmp=run/"gameplay-finalizing.mp4"
    subprocess.run(["ffmpeg","-v","error","-y","-i",str(fragment),"-map","0:v:0",
                    "-c","copy","-movflags","+faststart",str(tmp)],check=True)
    tmp.replace(output)
    print(f"Final {game['score']}; {game['frames']} steps, {number} decisions. {output}",flush=True)


if __name__=="__main__":
    main()
