"""Render and verify the first held-out loft that reached the named runner and led to a goal."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess

import cv2
import numpy as np
from central_runner_cross import targets
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import state_hash
from football_loop import football, state
from match_store import load_match, save
from phase_controls import keys_for, native_controls, options
from play_crowded_warning import read
from render_conceded_reels import clock
from measure_first_defender_action_values import FRESH
from test_central_runner_from_the_wing import OUT


def select():
    for i,seeds in enumerate(read(FRESH/'design.json')['seeds'],1):
        for seed in sorted(seeds):
            for r in read(OUT/'fresh'/f'seed-{seed}.json')['records']:
                old,new=r['choices']['usual'],r['choices']['valued']
                a,b=(r['arms'][k]['outcomes'] for k in (old,new))
                if new=='h' and b['named_h'] and b['central_control'] and b['goals_for']>a['goals_for']:
                    return FRESH/f'block-{i}'/f'match-{seed}.json',r
    raise ValueError('No confirmed scoring delivery to the indicated runner')


def capture(path,game,tick,arm,original):
    fs=game['features']
    name,ids,_=native_controls(*options(fs))
    keys=keys_for(*options(fs))
    cfg=dict(env_name=read(path.parent/'settings.json')['scenario'],representation='raw',
             other_config_options=dict(action_set=name,game_engine_random_seed=game['seed'],
                                       episode_number=game['seed']%2,render_resolution_x=960,render_resolution_y=540))
    core=football.create_environment(**cfg)
    cam=None
    frames=[]
    history=[]
    try:
        obs=core.reset()[0]
        for row in game['decisions'][:tick-10]:
            obs=core.step(ids[row['action']])[0][0]
        cam=football.create_environment(**cfg,render=True)
        cam.reset()
        cam.set_state(core.get_state())
        cam.disable_render()
        cam.render('rgb_array')
        buttons=arm['buttons']
        for age in range(-10,len(buttons)+1):
            s=state(obs,12,fs)
            if age<=0 or original:
                assert s==game['decisions'][tick+age]['state']
            view=cam.unwrapped.observation()[0]
            if state(view,12,fs)!=s:
                cam.set_state(core.get_state())
                cam.disable_render()
                cam.render('rgb_array')
                view=cam.unwrapped.observation()[0]
            assert state(view,12,fs)==s
            frame=cv2.cvtColor(view['frame'],cv2.COLOR_RGB2BGR)
            frames.append(cv2.resize(frame,(624,350),interpolation=cv2.INTER_AREA))
            history.append(dict(age=age,score=s['score'],owner=s['possession'],active=s['active']))
            if age<len(buttons):
                k=game['decisions'][tick+age]['reply'] if age<0 else buttons[age]
                obs=core.step(ids[keys[k]])[0][0]
                cam.step(ids[keys[k]])
        assert state_hash(s)==arm['end']
    finally:
        if cam is not None:
            cam.close()
        core.close()
    return frames,history


def put(frame,text,point,size,color=(239,245,244)):
    cv2.putText(frame,text,point,cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)


def main():
    path,r=select()
    game=load_match(path)
    seed,tick=r['seed'],r['tick']
    a,b=r['choices']['usual'],r['choices']['valued']
    initial=game['decisions'][tick]['state']
    target=targets(initial)[b]['shirt']
    with simulator_slot(interactive=True):
        tracks=[capture(path,game,tick,r['arms'][k],k==a) for k in (a,b)]
    first=next(v for v in tracks[1][1] if v['age']>0 and v['owner'] not in ([-1,-1],initial['possession']))
    assert first['owner']==[0,target]
    goal=next(v['age'] for v in tracks[1][1] if v['score'][0]>initial['score'][0])
    assert tracks[0][1][-1]['score']==initial['score']
    native=next(e for e in read(OUT/'button-to-physical-contact/results.json')['events']
                if (e['seed'],e['tick'])==(seed,tick))
    assert native['physical']=='high pass' and native['native_target']==target
    shots=[(age,n) for age,team,n,action in native['scoring_move'] if team==0 and action=='shot']
    assert len(shots)>=2 and shots[0][1]==target and shots[-1][0]<goal
    dest=OUT/'onside-runner-scoring-cross.mp4'
    with TemporaryDirectory(dir=OUT) as tmp:
        file=Path(tmp)/'clip.mp4'
        cmd=['ffmpeg','-v','error','-f','rawvideo','-s','1280x472','-pix_fmt','bgr24','-r','16','-i','pipe:0',
             '-an','-c:v','libx264','-preset','fast','-crf','18','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(file)]
        count=0
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
            for idx,(left,right) in enumerate(zip(tracks[0][0],tracks[1][0],strict=True)):
                age=idx-10
                if age>min(80,goal+8):
                    break
                image=np.full((472,1280,3),(37,30,24),np.uint8)
                put(image,f'Hard 11v11   |   {clock(tick)}   |   Same decision on the wing',(10,26),.67)
                put(image,'Usual context',(10,58),.62)
                put(image,'Context with onside receiver and nearby defenders',(650,58),.62)
                image[72:422,8:632]=left
                image[72:422,648:1272]=right
                for j,x in enumerate((10,650)):
                    score=tracks[j][1][idx]['score']
                    if age<0:
                        label=f'Inkling #{initial["active"]} in possession'
                    elif j==0:
                        label='Usual move: '+game['decisions'][tick]['action'].replace('_',' ')
                    elif age>=goal:
                        label=f'Goal for Inkling from #{shots[-1][1]}'
                    elif age>=shots[-1][0]:
                        label=f'Follow-up shot by #{shots[-1][1]}'
                    elif age>=shots[0][0]:
                        label=f'First shot by #{target}'
                    elif age>=first['age']:
                        label=f'Cross reached #{target}'
                    else:
                        label=f'Lofted cross toward #{target}'
                    put(image,f'{score[0]} - {score[1]}    {label}',(x,452),.63)
                repeats=15 if age==0 else 14 if age==goal else 2
                for _ in range(repeats):
                    enc.stdin.write(image.tobytes())
                count+=repeats
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError('Video encoding failed')
        stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
            '-show_entries','stream=nb_read_frames,codec_name,width,height','-of','json',str(file)]))['streams'][0]
        assert (stream['codec_name'],int(stream['nb_read_frames']),stream['width'],stream['height'])==('h264',count,1280,472)
        file.replace(dest)
    save(OUT/'onside-runner-scoring-cross.json',dict(seed=seed,tick=tick,initial=initial['score'],actor=initial['active'],
        receiver=target,receipt_after_seconds=first['age']/10,goal_after_seconds=goal/10,frames=count,
        original_button=a,crossing_button=b,physical_release=native['physical'],release_after_seconds=native['release_age']/10,
        observed_shots=shots,branch_endpoint_hashes=[r['arms'][k]['end'] for k in (a,b)]))
    print(seed,tick,target,first['age'],goal,count,flush=True)


if __name__=='__main__':
    main()
