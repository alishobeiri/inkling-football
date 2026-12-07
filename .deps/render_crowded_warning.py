"""Show both directions of the observed eight-second goal trade-off in paired hard matches."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from finish_ground_outlet_matches import state_hash
from match_store import load_match,save
from play_crowded_warning import OUT
from render_lead_contact_replay import outcome
from render_receiver_place_decision import render_pair


def main():
    cases={}
    for p in sorted(OUT.glob("screen-*/current/match-*.json")):
        q=p.parent.parent/"warning"/p.name
        if not q.exists():continue
        rows=[load_match(d)["decisions"] for d in (p,q)]
        t=next((j for j,(x,y) in enumerate(zip(*rows,strict=True)) if x["reply"]!=y["reply"]),None)
        if t is None or t<5 or t+80>=3001:continue
        assert rows[0][t]["state"]==rows[1][t]["state"] and rows[1][t]["crowded_warning"]["original"]==rows[0][t]["reply"]
        results=[outcome(r,t,80) for r in rows]
        delta=results[1]["ga"]-results[0]["ga"]
        if delta and delta not in cases:
            arms={a:dict(buttons="".join(r["reply"] for r in rs[t:t+81]),
                         checks={str(j):state_hash(r["state"]) for j,r in enumerate(rs[t:t+81])}) for a,rs in zip(("current","warning"),rows)}
            cases[delta]=(p,dict(seed=int(p.stem[6:]),tick=t,arms=arms),results)
        if set(cases)=={-1,1}:break
    assert set(cases)=={-1,1}
    dest=OUT/"two-goal-side-decisions.mp4"
    with TemporaryDirectory(dir=OUT) as tmp:
        folder=Path(tmp);manifest=[]
        for num,delta in enumerate((-1,1)):
            p,case,results=cases[delta];dst=folder/f"part-{num}.mp4"
            title="The goal-side turn helps stop this attack" if delta<0 else "The goal-side turn leaves this attack open"
            render_pair(p,case,("current","warning"),("Current player","With the early warning"),dst,
                        headline=title,post_ticks=80)
            manifest.append(dict(seed=case["seed"],tick=case["tick"],current=results[0],warning=results[1]))
        (folder/"clips.txt").write_text("file 'part-0.mp4'\nfile 'part-1.mp4'\n")
        subprocess.run(["ffmpeg","-loglevel","error","-y","-f","concat","-safe","0","-i",str(folder/"clips.txt"),
                        "-c","copy","-movflags","+faststart",str(folder/"reel.mp4")],check=True)
        video=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
              "-show_entries","stream=codec_name,width,height,nb_read_frames","-of","json",str(folder/"reel.mp4")]))["streams"][0]
        assert video["codec_name"]=="h264" and int(video["nb_read_frames"])>170
        (folder/"reel.mp4").replace(dest)
        save(OUT/"replay-examples.json",dict(cases=manifest,video=video,selection="Earliest seed per direction of the eight-second goal difference after the first different hosted button."))
    print(dest,flush=True)


if __name__=="__main__":main()
