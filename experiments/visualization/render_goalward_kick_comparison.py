"""Render the same regain from both verified, full-length native matches."""
import json
import subprocess

import cv2
import numpy as np

from hard_evals import TRIALS, check, verified_game
from render_conceded_reels import clock, write_text
from render_lead_pass_choice import track


def main():
    seed, start, choice, goal, end = 818018037, 467, 484, 513, 523
    trial = TRIALS / "own-goal-running-line-v1"
    paths = [TRIALS / "defender-trailing-ball-v1/screen-1/current", trial / "screen-1/challenger"]
    games = [verified_game(p, seed) for p in paths]
    check(games[0]["decisions"][choice]["state"] == games[1]["decisions"][choice]["state"], "Different regain")
    check([g["decisions"][choice]["reply"] for g in games] == ["s", "9"], "Different opening buttons")
    check(games[1]["decisions"][goal]["state"]["possession"] == [0,0], "The keeper is not in control")
    clips = [track(None, {"seed":seed}, "", start, end, path=p/f"match-{seed}.json") for p in paths]
    output = trial / "own-goal-comparison.mp4"
    staging = output.with_suffix(".partial.mp4")
    count = 0
    args = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1304x480","-r","10",
            "-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","19","-pix_fmt","yuv420p",
            "-movflags","+faststart",str(staging)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc, proc.stdin as pipe:
        for i in range(start,end+1):
            frame = np.full((480,1304,3), (29,36,28), np.uint8)
            write_text(frame,"#3 wins the ball while sprinting toward our goal",9,30,.87)
            for arm,(x,game,clip,title) in enumerate(zip((8,656),games,clips,("Original player","Running-line cue"),strict=True)):
                write_text(frame,title,x,62,.72)
                frame[73:433,x:x+640] = clip[i-start]
                cv2.rectangle(frame, (x+98,75),(x+307,100),(34,42,29),cv2.FILLED)
                a,b = game["decisions"][i]["state"]["score"]
                write_text(frame,f"{a} - {b}     {clock(i)}",x+103,94,.56)
                msg = "Same approach to the loose ball" if i < choice else (
                    "Own goal" if i >= goal and arm==0 else "Our keeper collects" if i >= goal else
                    "#3 requests a shot" if arm==0 else "#3 turns diagonally upfield")
                write_text(frame,msg,x,462,.70)
            repeats = 12 if i in (choice,goal) else 2
            pipe.write(frame.tobytes()*repeats)
            count += repeats
    check(proc.returncode==0, "Video encoder failed")
    stream = json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=nb_read_frames,width,height,codec_name","-of","json",str(staging)]))["streams"][0]
    check(int(stream["nb_read_frames"])==count and (stream["width"],stream["height"],stream["codec_name"])==(1304,480,"h264"),
          "Unexpected replay video")
    staging.replace(output)
    print(output, count, flush=True)


if __name__ == "__main__":
    main()
