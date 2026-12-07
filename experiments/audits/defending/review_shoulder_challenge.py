"""Find the first changed button from an identical state in each pair of shoulder-challenge fixtures."""
from collections import Counter
import json
from pathlib import Path
import sys

from match_store import load_match,save
from shoulder_challenge import alongside,briefing


def outcome(rows,i):
    start=rows[i]["state"]
    for t in range(i+1,min(i+101,len(rows))):
        s=rows[t]["state"]
        if s["score"]!=start["score"]:
            return dict(end="conceded" if s["score"][1]>start["score"][1] else "scored",ticks=t-i)
        if s["mode"]!="normal":
            return dict(end="stoppage",ticks=t-i)
        if s["possession"][0]==0:
            return dict(end="regained",ticks=t-i)
    return dict(end="window",ticks=min(100,len(rows)-1-i))


def review(folder,mode):
    pairs=[]
    for p in sorted((folder/mode).glob("match-*.json")):
        other=folder/"original"/p.name
        if not other.is_file():
            continue
        b,g=load_match(other),load_match(p)
        left,right=b["decisions"],g["decisions"]
        for i,(r,z) in enumerate(zip(left,right,strict=True)):
            assert z["state"]==r["state"]
            if z["reply"]!=r["reply"]:
                cue=briefing(g,i)
                assert cue and cue[2]=="challenge" and z["reply"]==cue[1][1] and alongside(r["state"])
                pairs.append(dict(seed=g["seed"],tick=i,shirt=r["state"]["active"],carrier=r["state"]["possession"][1],
                                  original_key=r["reply"],new_key=z["reply"],original=outcome(left,i),changed=outcome(right,i)))
                break
    counts={name:dict(Counter(c[name]["end"] for c in pairs)) for name in ("original","changed")}
    save(folder/(mode+"-first-challenges.json"),dict(pairs=pairs,summary=counts))
    print(folder.name,mode,len(pairs),counts,flush=True)
    for c in pairs:
        if c["original"]["end"]=="conceded" and c["changed"]["end"]=="regained":
            print("Regain in place of goal",c,flush=True)


def render(folder,mode,concession=False):
    import subprocess
    import tempfile
    import numpy as np
    from evaluate_inkling import simulator_slot
    from render_switch_pressure import capture,text,WHITE,GOLD
    pairs=json.loads((folder/(mode+"-first-challenges.json")).read_text())["pairs"]
    if concession:
        case=min((c for c in pairs if c["changed"]["end"]=="conceded" and c["original"]["end"]=="stoppage"),
                 key=lambda c:c["changed"]["ticks"])
    else:
        case=next(c for c in pairs if c["original"]["end"]=="conceded" and c["changed"]["end"]=="regained")
    first,seed=case["tick"],case["seed"]
    length=max(case[key]["ticks"] for key in ("original","changed"))+3
    with simulator_slot(interactive=True):
        sequences=[capture(m,first,folder=folder,seed=seed,frames_after=length) for m in ("original",mode)]
    assert sequences[0][4][0]==sequences[1][4][0]
    for seq,outcome in zip(sequences,(case["original"],case["changed"])):
        last=seq[4+outcome["ticks"]][0]
        if outcome["end"]=="conceded":
            assert last["score"][1]==seq[4][0]["score"][1]+1
        elif outcome["end"]=="regained":
            assert last["possession"][0]==0
        else:
            assert last["mode"]!="normal"
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        dest=Path(tmp)/"challenge.mp4"
        cmd=["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1240x496","-r","20","-i","pipe:0",
             "-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(dest)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder,encoder.stdin as pipe:
            for j,both in enumerate(zip(*sequences,strict=True)):
                panel=np.full((496,1240,3),(28,34,29),np.uint8)
                text(panel,"Running alongside the dribbler",16,37,.93,WHITE,2)
                text(panel,"Medium 11v11",1034,34,.67)
                for col,(s,action,pic),label,end in zip((13,626),both,("Usual defending","Step across the next touch"),
                                                       (case["original"],case["changed"]),strict=True):
                    text(panel,label,col,82,.77,GOLD,2)
                    panel[99:394,col:col+600]=pic
                    text(panel,f"Controlled #{s['active']}     {action.replace('_',' ')}",col,430,.69,WHITE,2)
                    side,owner=s["possession"]
                    note=f"Our #{owner} on the ball" if side==0 else f"Their #{owner} on the ball" if side==1 else "Loose ball"
                    if j-4>=end["ticks"]:
                        if end["end"]=="stoppage":
                            note=s["mode"].replace("_"," ").capitalize()
                        else:
                            note="Opponent scored" if end["end"]=="conceded" else "Inkling won the ball"
                    text(panel,note,col,466,.65)
                repeat=22 if j in (0,4,4+case["original"]["ticks"],4+case["changed"]["ticks"]) else 4
                pipe.write(panel.tobytes()*repeat)
        if encoder.returncode:
            raise RuntimeError("Replay video encoding failed")
        dest.replace(folder/("shoulder-challenge-conceded.mp4" if concession else "shoulder-challenge.mp4"))
    print(case,flush=True)


if __name__=="__main__":
    if "--video" in sys.argv:
        render(Path(sys.argv[1]),sys.argv[2],"--concession" in sys.argv)
    else:
        review(Path(sys.argv[1]),sys.argv[2])
