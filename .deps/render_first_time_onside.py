"""Show an actual onside-window decision through the ensuing attack on each matched pitch."""
from pathlib import Path
import subprocess,json
import cv2
import numpy as np
from audit_onside_timing import one
from compare_early_onside import OUT
from match_store import load_match,save
from render_lead_pass_choice import track
from render_conceded_reels import clock,write_text
from player_context import KEY_TO_ACTION

def main():
    stage='development';seed=17009;e=one((stage,seed));i=e['tick'];n=e['target'];root=OUT/stage
    assert e['outcomes']['early']['receiver']=='named receiver' and e['outcomes']['early']['gf']==1
    assert e['outcomes']['usual']['receiver']=='intercepted'
    arms=('usual','early')
    games={m:load_match(root/'medium'/m/f'match-{seed}.json') for m in arms}
    rows={m:g['decisions'] for m,g in games.items()}
    assert rows['usual'][i]['state']==rows['early'][i]['state']
    start=i-11
    finish=next(j for j in range(i+1,min(len(rows['early']),i+131)) if rows['early'][j]['state']['score']!=e['score'])
    team={m:next(j for j in range(i+1,finish+1) if rows[m][j]['state']['possession'][0]==1 or (rows[m][j]['state']['possession'][0]==0 and rows[m][j]['state']['possession'][1]!=rows[m][i]['state']['active'])) for m in arms}
    tracks={m:track(root,e,m,start,finish) for m in arms}
    dst=OUT/'early-onside-passing.mp4';temp=dst.with_suffix('.partial.mp4');frames=0
    with subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1304x484','-r','10','-i','pipe:0','-an','-c:v','libx264','-threads','2','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)],stdin=subprocess.PIPE) as enc,enc.stdin as sink:
        for t in range(start,finish+1):
            image=np.full((484,1304,3),(27,35,30),np.uint8)
            write_text(image,'Playing the runner in early',10,34,.90)
            write_text(image,'Medium 11v11  |  Same starting position',859,31,.6)
            for x,m in zip((8,656),arms):
                write_text(image,'Original decision' if m=='usual' else 'Earlier ground pass',x,64,.71)
                image[77:437,x:x+640]=tracks[m][t-start]
                home,away=rows[m][t]['state']['score']
                cv2.rectangle(image,(x+98,79),(x+307,102),(34,42,29),cv2.FILLED)
                write_text(image,f'{clock(t)}  INK {home} - {away} CPU',x+104,96,.44)
                if t<i:cap='Both versions see the same run.'
                elif t<team[m]:cap=('Continue with '+KEY_TO_ACTION[e['original']].replace('_',' ')) if m=='usual' else f'Play the ground pass toward #{n}.'
                elif m=='usual':cap='The opposition takes the ball.'
                else:cap=f'#{n} receives onside.' if t<finish else 'Inkling scores from the attack.'
                write_text(image,cap,x,465,.66)
            copies=10 if t==i else 18 if t==finish else 1
            sink.write(image.tobytes()*copies);frames+=copies
    assert enc.returncode==0
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height,codec_name','-of','json',str(temp)]))['streams'][0]
    assert int(probe['nb_read_frames'])==frames and probe['codec_name']=='h264'
    temp.replace(dst)
    save(OUT/'early-onside-video.json',dict(seed=seed,tick=i,first_control=team,goal_tick=finish,runner=n,verified_frames_per_source=finish-start+1,encoded=probe))
    print(dst,team,finish,flush=True)
if __name__=='__main__':main()
