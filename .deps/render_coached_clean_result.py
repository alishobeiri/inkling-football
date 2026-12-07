"""Show the same outlet decision and a later goal in two independently verified hard matches."""
import json
import subprocess

import cv2
import numpy as np
from evaluate_inkling import simulator_slot
from match_store import load_match,save
from play_coached_full_time_outlets import OUT
from qualify_full_time_pass_value import OUT as BASE
from render_conceded_reels import clock,write_text
from render_lead_pass_choice import track


def examples():
    result={}
    for p in OUT.glob('screen-*/value/match-*.json'):
        base=BASE/p.parent.parent.name/'current'/p.name
        a,b=load_match(base),load_match(p);x,y=a['decisions'],b['decisions']
        kind='gained' if b['score'][1]==0<a['score'][1] else 'lost' if a['score'][1]==0<b['score'][1] else None
        if not kind:continue
        t=next(j for j,(u,v) in enumerate(zip(x,y,strict=True)) if u['reply']!=v['reply'])
        assert x[t]['state']==y[t]['state'] and y[t]['forward_pass_value'] and (x[t]['reply'],y[t]['reply'])==('6','h')
        goal=next(j for j in range(t,3001) if x[j]['state']['score'][1]!=y[j]['state']['score'][1])
        if kind not in result or goal-t<result[kind][0]:result[kind]=(goal-t,base,p,t,goal)
    assert set(result)=={'gained','lost'}
    return result


def render(kind,a,b,t,goal,dest=None,labels=('Previous context','Coached passing context')):
    games=[load_match(p) for p in (a,b)];seed=games[0]['seed'];dest=dest or OUT/f'clean-sheet-{kind}.mp4';temp=dest.with_suffix('.partial.mp4')
    sections=[('First change in the match',t-7,min(t+50,goal-45)),('Later in the same match',goal-36,min(goal+6,3000))]
    assert sections[0][2]<sections[1][1]
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1304x496','-r','10','-i','pipe:0','-an','-c:v','libx264','-threads','2','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)]
    frames=0
    with simulator_slot(),subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc,proc.stdin as stream:
        for label,start,end in sections:
            views=[track(None,None,None,start,end,path=p) for p in (a,b)]
            for at in range(start,end+1):
                im=np.full((496,1304,3),(27,34,32),np.uint8)
                write_text(im,label,10,31,.83);write_text(im,'Hard 11v11  |  '+clock(at),958,31,.65)
                for j,(x,tag) in enumerate(zip((8,656),labels,strict=True)):
                    g=games[j];r=g['decisions'][at];s=r['state'];final=g['score']
                    write_text(im,f'{tag}   |   Full time {final[0]}-{final[1]}',x,65,.67)
                    im[76:436,x:x+640]=views[j][at-start]
                    cv2.rectangle(im,(x+96,77),(x+307,103),(32,40,31),cv2.FILLED)
                    write_text(im,f"{clock(at)}   INK {s['score'][0]} - {s['score'][1]} CPU",x+100,97,.45)
                    write_text(im,f"@ #{s['active']}   Button: {r['action'].replace('_',' ')}",x,469,.65)
                    if at==t:cv2.rectangle(im,(x+1,77),(x+638,435),(35,202,245),3)
                copies=8 if at in (t,goal,end) else 1;stream.write(im.tobytes()*copies);frames+=copies
    assert proc.returncode==0
    meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=codec_name,width,height,nb_read_frames','-of','json',str(temp)]))['streams'][0]
    assert (meta['codec_name'],meta['width'],meta['height'],int(meta['nb_read_frames']))==('h264',1304,496,frames)
    temp.replace(dest)
    return dict(seed=seed,first_decision=t,later_goal=goal,previous=games[0]['score'],coached=games[1]['score'],native_tick_ranges=[v[1:] for v in sections],video=dest.name,stream=meta)


def main():
    result={kind:render(kind,a,b,t,goal) for kind,(_,a,b,t,goal) in examples().items()}
    save(OUT/'replays.json',result);print(result,flush=True)


def guarded():
    from play_two_goal_outlet_guard import OUT as G
    from play_crowded_warning import read
    r=read(OUT/'replays.json')['lost'];seed=r['seed'];name=f'match-{seed}.json'
    a=next(OUT.glob(f'screen-*/value/{name}'));b=G/a.parent.parent.name/'value'/name
    x,y=load_match(a),load_match(b);assert x['score']==[4,1] and y['score']==[4,0]
    start=next(i for i,(u,v) in enumerate(zip(x['decisions'],y['decisions'],strict=True)) if u['reply']!=v['reply'])
    assert start==r['first_decision'] and (x['decisions'][start]['reply'],y['decisions'][start]['reply'])==('h','6')
    goal=next(i for i in range(start,3001) if x['decisions'][i]['state']['score'][1]!=y['decisions'][i]['state']['score'][1])
    info=render('guarded',a,b,start,goal,G/'two-goal-lead-replay.mp4',('Coached forward pass','Keep the safer carry'))
    info['coached_score']=info.pop('previous');info['guarded_score']=info.pop('coached')
    save(G/'replay.json',info);print(info,flush=True)


if __name__=='__main__':
    import sys
    if '--guard' in sys.argv:guarded()
    else:main()
