"""Diagnostic native-action controllers for testing possible tactics. These scores are never Inkling results."""
import argparse, json, math, subprocess, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from tactical_context import direction, KEYS
from player_context import ACTIONS, KEY_TO_ACTION
from gfootball import env as football
from math import hypot, cos, sin, pi

ORDER = {k:ACTIONS.index(v) for k,v in KEY_TO_ACTION.items()}
VECTORS = [(k,cos(i*pi/4),sin(i*pi/4)) for i,k in enumerate(KEYS)]
Y = 83.6/54.4

def run(params):
    variant,seed,interval=params
    kinds=variant.split('.')
    env=football.create_environment(env_name='11_vs_11_stochastic',representation='raw',
         other_config_options={'game_engine_random_seed':seed,'episode_number':seed%2})
    actions=Counter()
    try:
        obs=env.reset()[0]; done=False; tick=0
        owner_pos=[]; concessions=[]
        while not done:
            s=obs
            a=s['active']; me=s['left_team'][a]; x,y=float(me[0]),float(me[1])*Y
            b=s['ball']; bx,by=float(b[0]),float(b[1])*Y
            team=int(s['ball_owned_team']); carrier=int(s['ball_owned_player'])
            gap=hypot(bx-x,by-y)
            their=s['right_team']; ours=s['left_team']
            sticky=s['sticky_actions']; sprint=bool(sticky[8])
            held=next((k for k,on in zip('47896321',sticky[:8]) if on),None)
            k='5'
            if team!=0:
                vel = s['right_team_direction'][carrier] if team==1 else s['ball_direction']
                lead = min(20,max(1,gap/.013)) if 'lead' in kinds else 0
                if 'leadfree' in kinds and team==-1:lead=min(14,gap/.018)
                if 'leadman' in kinds and team==1:lead=min(10,gap/.017)
                tx=max(-.98,min(.99,bx+lead*float(vel[0])))
                ty=max(-.63,min(.63,by+lead*float(vel[1])*Y))
                if team==1 and 'inside' in kinds:
                    tx-= min(.055,gap*.17); ty *= .96
                if team==1 and 'cut' in kinds:
                    tt=min(24,max(1,gap/.010))
                    tx=bx+float(vel[0])*tt-.02
                    ty=by+float(vel[1])*Y*tt
                if team==1 and 'line' in kinds:
                    tt=min(15,gap/.014)
                    tx=bx+float(vel[0])*tt
                    ty=by+float(vel[1])*Y*tt
                    if x>bx-.025: tx-=min(.10,gap*.45);ty*=.92
                if team==-1 and 'flight' in kinds and hypot(float(vel[0]),float(vel[1])*Y)>.027:
                    tt=min(11,gap/.018);tx=bx+float(vel[0])*tt;ty=by+float(vel[1])*Y*tt
                if team==1 and 'gate' in kinds and x>bx+.015:
                    tx -= min(.085, gap*.5)
                if team==1 and 'danger' in kinds and bx<-.64:
                    tx -= .035; ty *= .94
                if 'pursuit' in kinds or 'pursuitman' in kinds and team==1:
                    svx=float(vel[0]);svy=float(vel[1])*Y
                    closest=None
                    for dt in range(2,36,2):
                        horizon=(1-.975**dt)/.025 if team==-1 else min(dt,15)
                        px=max(-.99,min(.99,bx+svx*horizon));py=max(-.63,min(.63,by+svy*horizon))
                        rem=hypot(px-x,py-y) - dt*.013
                        if closest is None or rem<closest[0]:closest=(rem,px,py)
                        if rem<0:break
                    _,tx,ty=closest
                if 'anticipate' in kinds:
                    ownv=s['left_team_direction'][a]
                    tx-=2.5*float(ownv[0]);ty-=2.5*float(ownv[1])*Y
                if 'shield' in kinds and team==-1 and float(vel[0])<-.012 and bx<.28:
                    landing=(max(-.95,bx+float(vel[0])*9),by+float(vel[1])*Y*9)
                    od=hypot(landing[0]-x,landing[1]-y)
                    en=min(hypot(float(q[0])-landing[0],float(q[1])*Y-landing[1]) for q in their)
                    if en+.045<od:
                        tx=landing[0]-.075;ty=landing[1]*.89
                k=direction((tx,ty),(x,y))
                if not sprint and (held==k or gap>.12) and 'nosprint' not in kinds:k='r'
                if team==1 and 'slide' in kinds and gap<.04 and x<=bx+.008:k='t'
            else:
                owner_pos.append(x)
                if carrier != a:
                    k='6'
                else:
                    nx=(their[:,0]-x); ny=(their[:,1]*Y-y)
                    pressure=float(np.hypot(nx,ny).min())
                    shot_x=.70 if 'early' in kinds else .80
                    if 'fastshot' in kinds:shot_x=.65
                    if 'midshot' in kinds:shot_x=.74
                    if (x>shot_x and abs(y)<(.26 if 'early' in kinds else .23)) or ('chip' in kinds and x>.44 and abs(y)<.25 and float(their[0][0])<.78):k='s'
                    elif int(s['game_mode']) in (2,3,4,5):
                        k='h' if int(s['game_mode'])==4 else 'l'
                    elif not sprint and 'nosprint' not in kinds:k='r'
                    elif 'dribble' in kinds and not sticky[9]: k='d'
                    elif 'right' in kinds:k='6' if x<(.66 if 'center' in kinds else .76) else direction((.93,0),(x,y))
                    else:
                        scores=[]
                        for key,dx,dy in VECTORS:
                            step=.13
                            tx,ty=x+step*dx,y+step*dy
                            if abs(ty)>.63 or abs(tx)>1:continue
                            along=nx*dx+ny*dy
                            cross=np.abs(nx*dy-ny*dx)
                            front=(along>.004)&(along<.21)
                            clear=min(.13,float(cross[front].min())) if front.any() else .13
                            direct=hypot(1-x,y)-hypot(1-tx,ty)
                            bonus=.025 if held==key else 0
                            scores.append((clear+1.18*direct+bonus,key))
                        k=max(scores)[1] if scores else '6'
                        if 'pass' in kinds and x<.7:
                            receivers=[]
                            line=max(bx,float(sorted(their[:,0])[-2]),0)
                            for i,p in enumerate(ours):
                                if i in (a,0) or p[0]>line+.002:continue
                                dx=float(p[0])-x;dy=float(p[1])*Y-y; length=hypot(dx,dy)
                                if not (.10<length<.65 and dx>.075):continue
                                dot=(nx*dx+ny*dy)/length
                                cross=np.abs(nx*dy-ny*dx)/length
                                path=(dot>.02)&(dot<length+.025)
                                space=float(cross[path].min()) if path.any() else 1.5
                                near=float(np.hypot(nx-dx,ny-dy).min())
                                if space < .04+.045*length or near<.06:continue
                                receivers.append((dx+.35*min(.25,space)+.4*min(.25,near),direction((x+dx,y+dy),(x,y)),length))
                            if receivers and (pressure<.1 or 'always' in kinds):
                                _,aim,dist=max(receivers)
                                k=('p' if dist<.28 else 'l') if aim==held else aim
            if team==-1 and 'firsttime' in kinds and x>.63 and abs(y)<.23 and gap<.066 and float(b[2])<1.25:
                opgap=min(hypot(float(p[0])-bx,float(p[1])*Y-by) for p in their)
                if opgap>gap*.85:k='s'
            if a==0 and team!=0 and 'keeper' in kinds and bx<-.62:
                v=s['ball_direction'];vx=float(v[0]);vy=float(v[1])*Y
                if vx<-.006:
                    dy=max(-.065,min(.065,by+vy*max(0,min(16,(x-bx)/vx))))-y
                    k='x' if abs(dy)<.012 else '2' if dy>0 else '8'
            if team==0 and carrier==a and 'protect' in kinds and s['score'][0]>s['score'][1] and x<.68:
                press = min(hypot(float(q[0])-x,float(q[1])*Y-y) for q in their)
                if press<.11:
                    nx=their[:,0]-x;ny=their[:,1]*Y-y
                    rec=[]
                    for i,p in enumerate(ours):
                        dx=float(p[0])-x;dy=float(p[1])*Y-y;lg=hypot(dx,dy)
                        if i in (0,a) or not .095<lg<.43 or dx<-.19 or p[0]>max(bx,sorted(their[:,0])[-2],0):continue
                        pr=(nx*dx+ny*dy)/lg; near=(pr>.012)&(pr<lg+.025); cr=np.abs(nx*dy-ny*dx)/lg
                        openlane=float(cr[near].min()) if near.any() else .24
                        room=float(np.hypot(nx-dx,ny-dy).min())
                        if openlane>.055 and room>.085:rec.append((min(room,.25)*.60+min(openlane,.20)*.65+dx*.4-lg*.2,direction((x+dx,y+dy),(x,y)),lg))
                    if rec:
                        _,aim,leng=max(rec)
                        k=('p' if leng<.28 else 'l') if aim==held else aim
            if 'lazyD' in kinds and team!=0:k='5'
            if int(s['game_mode'])==1 and gap<.04 and team!=1:k='p'
            actions[k]+=1
            for j in range(interval):
                ob,_,done,_=env.step(ORDER[k] if j==0 else 0);tick+=1
                if ob[0]['score'][1]!=obs['score'][1]:concessions.append(tick)
                obs=ob[0]
                if done:break
        return dict(controller='diagnostic rules, not Inkling',variant=variant,seed=seed,interval=interval,score=list(map(int,obs['score'])),shots=actions['s'],passes=actions['p']+actions['l']+actions['h'],max_carry_x=round(max(owner_pos,default=-1),3),conceded_at=concessions)
    finally:env.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--variants',nargs='+',required=True);p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--interval',type=int,default=2);p.add_argument('--jobs',type=int,default=5);args=p.parse_args()
    dest=ROOT/'runs/reliability/diagnostic-controls.jsonl'
    previous=[json.loads(s) for s in dest.read_text().splitlines()] if dest.exists() else []
    already={(r['variant'],r['seed'],r['interval']) for r in previous}
    todo=[(v,s,args.interval) for v in args.variants for s in args.seeds if (v,s,args.interval) not in already]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool,dest.open('a',buffering=1) as output:
        for f in as_completed([pool.submit(run,t) for t in todo]):
            r=f.result();print(json.dumps(r),file=output);print(r['variant'],r['seed'],r['score'],r['shots'],flush=True)
