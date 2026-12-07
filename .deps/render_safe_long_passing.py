"""Render two matched decisions from the selected onside-outlet experiment with native state verification."""
from pathlib import Path
import json,subprocess
import cv2
import numpy as np
from compare_situational_long import OUT
from compare_early_onside import OUT as EARLY
from early_onside_pass import KEY_TO_ACTION
from match_store import load_match,save
from render_conceded_reels import clock,write_text
from render_lead_pass_choice import track

def main():
    root=OUT/'development';arms=('usual','support')
    data=json.loads((root/'support-changed-passes.json').read_text())['events']
    by_id={e['seed']:e for e in data};seeds=[17018,17010]
    cases=[]
    for j,seed in enumerate(seeds):
        e=by_id[seed];i=e['tick'];a,b=[e['results'][m]['first'] for m in arms]
        assert b[0]=='completed' and a[0]==('offside' if j==0 else 'opponent control')
        games={m:load_match(root/'medium'/m/f'match-{seed}.json') for m in arms}
        rs={m:v['decisions'] for m,v in games.items()}
        if j==0:
            assert any(w['awarded_to']==1 and w['decision']==a[1]-1 for w in json.loads((EARLY/'development/referee'/f'medium-usual-match-{seed}.json').read_text())['offsides'])
            end=max(a[1],b[1])+5
        else:end=next(t for t in range(i+1,i+131) if rs['usual'][t]['state']['score'][1]>e['score'][1])
        start=i-8;frames={m:track(root,e,m,start,end) for m in arms}
        cases.append((e,rs,start,end,frames))
    output=OUT/'supporting-passes.mp4';tmp=output.with_suffix('.partial.mp4');nframes=0
    with subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1304x484','-r','10','-i','pipe:0','-an','-c:v','libx264','-threads','2','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE) as enc,enc.stdin as sink:
        for chapter,(e,rs,start,end,frames) in enumerate(cases):
            i=e['tick'];a,b=[e['results'][m]['first'] for m in arms]
            for t in range(start,end+1):
                image=np.full((484,1304,3),(27,35,30),np.uint8)
                title='Finding the onside teammate' if chapter==0 else 'Passing out of pressure'
                write_text(image,title,10,34,.90);write_text(image,'Medium 11v11  |  Same starting position',859,31,.6)
                for x,m in zip((8,656),arms):
                    write_text(image,'Original long pass' if m=='usual' else 'Check the supporting option',x,64,.7)
                    image[77:437,x:x+640]=frames[m][t-start]
                    h,o=rs[m][t]['state']['score'];cv2.rectangle(image,(x+98,79),(x+307,102),(34,42,29),cv2.FILLED)
                    write_text(image,f'{clock(t)}  INK {h} - {o} CPU',x+104,96,.44)
                    if t<i:caption='Same position before the decision.'
                    elif m=='usual':
                        if t<a[1]:caption='Inkling requests the long pass.'
                        elif chapter==0:caption='Offside. A free kick for the opponent.'
                        else:caption='The opposition intercepts.' if t<end else 'The opposition scores.'
                    else:
                        if t<b[1]:caption='Turn '+KEY_TO_ACTION[e['choice'][1]].replace('_',' ')+' toward support.'
                        else:caption=f'Our #{b[2]} receives the ball onside.'
                    write_text(image,caption,x,466,.65)
                copies=10 if t==i else 15 if t==end else 2 if chapter==0 else 1
                sink.write(image.tobytes()*copies);nframes+=copies
    assert enc.returncode==0
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=codec_name,width,height,nb_read_frames','-of','json',str(tmp)]))['streams'][0]
    assert int(probe['nb_read_frames'])==nframes and probe['codec_name']=='h264'
    tmp.replace(output);save(OUT/'supporting-passes-video.json',dict(seeds=seeds,intervals=[(start,end) for e,r,start,end,frames in cases],stream=probe))
    print(output,nframes,flush=True)
if __name__=='__main__':main()
