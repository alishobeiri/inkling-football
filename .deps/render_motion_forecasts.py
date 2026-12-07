"""Compare two genuine Inkling turns where the same button change had opposite effects."""
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from audit_running_balls import fixtures
from check_duel_menus import records
from evaluate_inkling import simulator_slot
from match_store import load_match,save
from render_carrier_duel import capture
from render_restart_drop import text,WHITE,GOLD
from sample_duel_motion import OUT


def choices(style):
    return {(r["seed"],r["tick"]):r for r in json.loads((OUT/f"train-{style}-choices.json").read_text())}


def examples():
    plain=choices("all_directions")
    forecasts=choices("expanded_forecast")
    pairs={}
    for key,r in forecasts.items():
        before=plain[key]
        delta=r["ga"]-r["parent_ga"]
        if delta==0 or before["chosen"]!=r["observed"] or r["chosen"]==r["observed"]:
            continue
        if r["observed"] not in "63214789" or r["chosen"] not in "63214789":
            continue
        pair=(r["observed"],r["chosen"])
        pairs.setdefault(pair,{}).setdefault(delta,[]).append(key)
    pair=next(p for p,results in sorted(pairs.items()) if -1 in results and 1 in results)
    return [(min(pairs[pair][delta]),pair,delta) for delta in (-1,1)]


def main():
    paths={int(p.stem.split("-")[-1]):p for p in fixtures()}
    manifest=[]
    with tempfile.TemporaryDirectory(dir=OUT) as working:
        file=Path(working)/"duels.mp4"
        cmd=["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1240x498","-r","20","-i","pipe:0",
             "-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(file)]
        with simulator_slot(interactive=True),subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder,encoder.stdin as sink:
            for (seed,tick),(before,after),delta in examples():
                path=paths[seed]
                g=load_match(path)
                case=next(r for r in records(path,"train",True) if r["tick"]==tick)
                streams=[capture(g,path,case,k,tick) for k in ("usual",after)]
                starts=[s[6][0]["score"][1] for s in streams]
                goals=[next((j for j,(s,_,_) in enumerate(stream) if s["score"][1]>start),None)
                       for stream,start in zip(streams,starts)]
                assert sum(j is not None for j in goals)==1
                goal=next(j for j in goals if j is not None)
                manifest.append(dict(seed=seed,tick=tick,original=before,forecast=after,
                                     goal_after_seconds=(goal-6)/10,conceding_prompt="forecast" if delta>0 else "original"))
                from player_context import KEY_TO_ACTION
                for j,pair in enumerate(zip(*streams)):
                    if j>goal+4:
                        break
                    panel=np.full((498,1240,3),(28,34,29),np.uint8)
                    title="The change prevented a goal" if delta<0 else "The same change allowed a goal"
                    text(panel,title,17,39,.92,WHITE,2)
                    text(panel,"Medium 11v11",1045,36,.65)
                    for left,(state,k,image),label in zip((14,627),pair,("Original choice","Inkling with forecasts")):
                        text(panel,label,left,83,.77,GOLD,2)
                        panel[100:395,left:left+600]=image
                        button=KEY_TO_ACTION.get(k,k).replace("_"," ").replace("bottom","down").replace("top","up")
                        text(panel,f"Controlled #{state['active']}     Button: {button}",left,429,.68,WHITE,2)
                        score=state["score"]
                        elapsed=(j-6)/10
                        note="First decision" if j==6 else f"{elapsed:.1f} s after the decision" if j>6 else "Before the decision"
                        text(panel,f"Inkling {score[0]} - {score[1]} CPU     {note}",left,469,.62)
                    sink.write(panel.tobytes()*(25 if j in (0,6,goal) else 3))
        if encoder.returncode:
            raise RuntimeError("Encoding the duel comparison failed")
        file.replace(OUT/"two-first-steps.mp4")
    save(OUT/"two-first-steps.json",manifest)
    print(manifest,flush=True)


if __name__=="__main__":
    main()
