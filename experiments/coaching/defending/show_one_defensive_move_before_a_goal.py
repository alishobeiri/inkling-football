"""Render the same Hard attack with the actual defensive button and its verified alternative."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess

import numpy as np

from evaluate_inkling import simulator_slot
from match_store import load_match,save
from play_crowded_warning import read
from player_context import KEY_TO_ACTION
from qualify_unranked_defender_options import OUT as STUDY
from render_conceded_reels import clock
from replay_available_moves_before_a_first_goal import OUT
from show_central_runner_cross import capture,put


def main():
    rows=read(OUT/'results.json')['screen']['events']
    row=min((r for r in rows if r['reason']=='shown without a stable alternative'
             and r['usual']['goals_against']==1 and r['alternative']['goals_against']==0),key=lambda r:r['seed'])
    seed,tick=row['seed'],row['tick']
    path=next(STUDY.glob(f'screen-*/challenger/match-{seed}.json'))
    game=load_match(path)
    r=next(v for v in read(OUT/'screen'/f'seed-{seed}.json')['records'] if v['tick']==tick)
    keys=[r['choices'][k] for k in ('usual','alternative')]
    initial=game['decisions'][tick]['state']
    actor=initial['active']
    with simulator_slot(interactive=True):
        tracks=[capture(path,game,tick,r['arms'][k],j==0) for j,k in enumerate(keys)]
    goal=next(s['age'] for s in tracks[0][1] if s['score'][1]>initial['score'][1])
    assert all(s['score'][1]==initial['score'][1] for s in tracks[1][1])
    dest=OUT/'one-defensive-step.mp4'
    with TemporaryDirectory(dir=OUT) as tmp:
        video=Path(tmp)/'game.mp4'
        command=['ffmpeg','-v','error','-f','rawvideo','-s','1280x472','-pix_fmt','bgr24','-r','16',
                 '-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','18','-threads','2',
                 '-pix_fmt','yuv420p','-movflags','+faststart',str(video)]
        count=0
        with subprocess.Popen(command,stdin=subprocess.PIPE) as enc:
            for i in range(len(tracks[0][0])):
                image=np.full((472,1280,3),(35,37,28),dtype=np.uint8)
                age=tracks[0][1][i]['age']
                put(image,f'Hard 11v11   |   {clock(tick+age)}   |   '+(
                    'Same position' if age<0 else f'{age/10:.1f} s after the choice'),(22,31),.68)
                for j,(frames,hist) in enumerate(tracks):
                    x=12+j*638
                    image[70:420,x:x+624]=frames[i]
                    move=KEY_TO_ACTION[keys[j]].replace('_',' ')
                    put(image,('Match' if j==0 else 'Replay')+f'   |   #{actor} moves {move}',(x,59),.59)
                    s=hist[i]
                    score=s['score']
                    team,shirt=s['owner']
                    words='Loose ball' if team<0 else ('Inkling' if team==0 else 'Opponent')+f' #{shirt} in possession'
                    if j==0 and age>=goal:
                        words='Opponent scored'
                    put(image,f'{score[0]} - {score[1]}     {words}',(x,451),.65)
                repeat=14 if age in (0,goal) else 2
                for _ in range(repeat):
                    enc.stdin.write(image.tobytes())
                count+=repeat
            enc.stdin.close()
            assert enc.wait()==0
        probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
            '-show_entries','stream=codec_name,width,height,nb_read_frames','-of','json',str(video)]))['streams'][0]
        assert (probe['codec_name'],probe['width'],probe['height'],int(probe['nb_read_frames']))==('h264',1280,472,count)
        video.replace(dest)
    save(OUT/'one-defensive-step.json',dict(seed=seed,initial_score=initial['score'],tick=tick,actor=actor,
        live=keys[0],alternative=keys[1],seconds_to_goal=goal/10,window_seconds=8,frames=count,
        ending_scores=[track[1][-1]['score'] for track in tracks],
        state_hashes=[r['arms'][k]['end'] for k in keys]))
    print(dest,seed,tick,goal/10,flush=True)


if __name__=='__main__':
    main()
