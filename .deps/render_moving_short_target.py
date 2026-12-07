"""Replay a single pass where the runner on the original heading changes during the wind-up."""
import cv2,json,subprocess
import numpy as np
from probe_moving_short_target import OUT,SUPPORT
from match_store import load_match,save
from render_lead_pass_choice import track
from render_conceded_reels import clock,write_text
from pathlib import Path

def main():
    t=json.loads((OUT/'focal-video-trace.json').read_text());p=Path(t['source'])
    if not p.is_absolute():p=p.resolve()
    actual=load_match(p);rs=actual['decisions'];src=SUPPORT/'confirmation';assert p.parent==(src/'medium/support')
    i=t['start'];e={'seed':actual['seed']};ms=('usual','track_shirt')
    a,b=(t['outcomes'][m] for m in ms)
    assert a['first'][0]=='offside' and a['ga']==1 and b['first'][0]=='completed' and b['first'][2]==6 and b['ga']==0
    start=i-14;end=t['arms']['usual'][-1]['frame']
    assert end==2498 and t['arms']['usual'][-1]['state']['score']==[5,2]
    frames={m:track(src,e,'support',start,end,t['arms'][m]) for m in ms}
    output=OUT/'keep-the-pass-on-number-six.mp4';tmp=output.with_suffix('.partial.mp4');nframes=0
    with subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1304x484','-r','10','-i','pipe:0','-an','-c:v','libx264','-threads','2','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE) as enc,enc.stdin as sink:
        for tick in range(start,end+1):
            img=np.full((484,1304,3),(27,35,30),np.uint8)
            write_text(img,'Keeping the pass on #6',10,34,.90);write_text(img,'Medium 11v11  |  Same starting position',859,31,.6)
            for x,m in zip((8,656),ms):
                write_text(img,'Keep the original aim' if m=='usual' else 'Adjust the aim as #6 moves',x,64,.7)
                img[77:437,x:x+640]=frames[m][tick-start]
                s=rs[tick]['state'] if tick<i else t['arms'][m][tick-i]['state']
                h,o=s['score'];cv2.rectangle(img,(x+98,79),(x+307,102),(34,42,29),cv2.FILLED)
                write_text(img,f'{clock(tick)}  INK {h} - {o} CPU',x+104,96,.44)
                if tick<2431:msg='The defender wins possession.'
                elif tick<i:msg='Short pass requested. #6 is onside.'
                elif m=='usual':
                    if tick<a['first'][1]:msg='#9 moves into the original passing lane.'
                    elif tick<end:msg='Offside. Their free kick starts the attack.'
                    else:msg='The opponent scores before Inkling regains it.'
                else:msg='Angle the pass toward #6.' if tick<b['first'][1] else '#6 receives onside.'
                write_text(img,msg,x,465,.61)
            copies=12 if tick in (i,a['first'][1]) else 16 if tick==end else 2 if tick<i+17 else 1
            sink.write(img.tobytes()*copies);nframes+=copies
    assert enc.returncode==0
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height,codec_name','-of','json',str(tmp)]))['streams'][0]
    assert int(probe['nb_read_frames'])==nframes and probe['codec_name']=='h264';tmp.replace(output)
    save(OUT/'video-verification.json',dict(seed=e['seed'],start=start,end=end,realigned=i,offside=a['first'],new_receiver=b['first'],stream=probe))
    print(output,nframes,flush=True)
if __name__=='__main__':main()
