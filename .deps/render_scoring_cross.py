"""Verify a scoring cross against its native match and draw the saved trajectory overhead."""
from pathlib import Path
import argparse
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from football_loop import football,state
from crossing_play import crossing_events
from match_store import load_match
from pressure_controls import native_controls
from render_comparison import panel


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("match",type=Path);p.add_argument("out",type=Path)
    args=p.parse_args();g=load_match(args.match)
    event=next(e for e in crossing_events(g) if "goal" in e)
    begin=max(0,event["cross"]-36);end=min(g["frames"],event["goal"]+16)
    settings=json.loads((args.match.parent/"settings.json").read_text())
    features=g["features"];name,indices,_=native_controls("pressure" in features)
    env=football.create_environment(env_name=settings["scenario"],representation="raw",
        other_config_options={"action_set":name,"game_engine_random_seed":g["seed"],"episode_number":g["seed"]%2,
                              "render_resolution_x":960,"render_resolution_y":540})
    rows={r["frame"]:r for r in g["decisions"]}
    tmp=args.out.with_suffix(".partial.mp4");encoder=None
    try:
        obs=env.reset()[0]
        key="5"
        for tick in range(end+1):
            row=rows.get(tick)
            if row and state(obs,g["view"],features)!=row["state"]:
                raise ValueError(f"Native observation diverged at {tick}; no verified clip published")
            if row:
                key=row["reply"]
            if tick==begin:
                encoder=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24",
                    "-s","640x450","-r","10","-i","pipe:0","-an","-c:v","libx264","-preset","veryfast",
                    "-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)],stdin=subprocess.PIPE)
            if encoder:
                title=("Working down the wing" if tick<event["cross"] else "Lofted delivery from the wing"
                       if tick<event["shot"] else "Central runner takes the shot" if tick<event["goal"] else "Goal for Inkling")
                frame=panel(obs,title,key).tobytes()
                encoder.stdin.write(frame)
            if tick<end:
                obs=env.step(indices[row["action"]] if row else 0)[0][0]
        assert list(obs["score"])[0]==event["score"][0]+1
        for _ in range(10):
            encoder.stdin.write(frame)
        encoder.stdin.close()
        if encoder.wait():raise RuntimeError("Encoder failed")
        tmp.replace(args.out)
        print(json.dumps(dict(seed=g["seed"],begin=begin,end=end,event=event,score=list(map(int,obs["score"])))))
    finally:
        if encoder and encoder.poll() is None:
            encoder.stdin.close();encoder.wait()
        if tmp.exists():tmp.unlink()
        env.close()


if __name__=="__main__":main()
