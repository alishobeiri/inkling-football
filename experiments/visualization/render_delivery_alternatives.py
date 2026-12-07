"""Show how two verified hosted games diverged at their first changed pass."""
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from finish_ground_outlet_matches import state_hash
from match_store import load_match,save
from pass_delivery_value import NAMES
from play_crowded_warning import read
from play_delivery_alternatives import OUT,PREVIOUS,BLOCK
from render_receiver_place_decision import render_pair


def main():
    study=read(OUT/'screen.json'); examples={}
    for r in study['pairs']:
        if not (ev:=r.get('first_choice')):continue
        a,b=ev['arms'].values(); x,y=a['next_touch'],b['next_touch']
        if not x or not y or x[0]==y[0]:continue
        examples.setdefault('better' if y[0]==0 else 'worse',(r,ev))
    if not examples:return
    with TemporaryDirectory() as folder:
        clips=[];meta=[]
        for j,(kind,(r,ev)) in enumerate(examples.items()):
            n=r['seed'];t=ev['tick']; current=next(PREVIOUS.glob(f'{BLOCK}-*/current/match-{n}.json'))
            revised=next(OUT.glob(f'screen-*/forecast/match-{n}.json'));case=dict(seed=n,tick=t,arms={}); labels=[]
            for label,path in [('current',current),('forecast',revised)]:
                rows=load_match(path)['decisions'];window=rows[t:t+61];assert len(window)==61
                info=ev['arms'][label];team,shirt,_=info['next_touch'];side='Our' if team==0 else 'Their'
                case['arms'][label]=dict(buttons=''.join(r['reply'] for r in window),checks={str(k):state_hash(r['state']) for k,r in enumerate(window)})
                labels.append(f"{NAMES[info['button']].capitalize()}    {side} #{shirt} touches it next")
            clip=Path(folder)/f'{j}.mp4';render_pair(current,case,('current','forecast'),labels,clip,
                headline='Original player (left) and pass forecast (right)',mark_decision=True,post_ticks=60,decision_label='PASS REQUEST')
            clips.append(clip);meta.append(dict(seed=n,tick=t,example=kind,choice=ev,full_time=[r['current'],r['forecast']]))
        dest=OUT/'matched-passes.mp4';temp=dest.with_suffix('.partial.mp4')
        if len(clips)==1:clips[0].replace(temp)
        else:
            args=['ffmpeg','-y','-nostdin','-v','error']
            for clip in clips:args+=['-i',str(clip)]
            subprocess.run(args+['-filter_complex',f'[0:v][1:v]concat=n={len(clips)}:v=1:a=0[v]','-map','[v]','-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)],check=True)
        stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=codec_name,width,height,nb_read_frames,duration','-of','json',str(temp)]))['streams'][0]
        assert stream['codec_name']=='h264' and int(stream['nb_read_frames'])==len(clips)*156
        temp.replace(dest);save(OUT/'video.json',dict(examples=meta,stream=stream));print(dest,flush=True)

if __name__=='__main__':main()
