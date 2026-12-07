"""Compare the defender's last half-second before failed and successful own-half regain outlets."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist,hypot
from match_store import load_match,save
from measure_delivery_alternatives import OUT,fixtures
from pass_delivery_value import BUTTONS
from play_crowded_warning import read
from shot_preparation import metres


def one(job):
    stage,path=job;g=load_match(path);rows=g['decisions'];records=[]
    for r in read(OUT/stage/path.name)['records']:
        t=r['tick'];s=rows[t]['state'];n=s['active'];j=t-1
        while j>=0 and rows[j]['state']['mode']=='normal' and rows[j]['state']['possession']==[0,n] and rows[j]['state']['active']==n:j-=1
        if t-j>3:continue
        for z in range(j,max(-1,j-50),-1):
            old=rows[z]['state'];side,shirt=old['possession']
            if old['mode']!='normal' or old['score']!=s['score'] or side==0:break
            if side==-1:continue
            geom=r['routes'];original=r['original'];options=[k for k in BUTTONS if k==original or k in geom and not geom[k]['offside'] and (k!='h' or geom[k]['gain']>=5 and geom[k]['shirt']!=0)]
            completed=any(r['arms'][k]['next_touch'] and r['arms'][k]['next_touch'][0]==0 for k in options)
            prior=rows[max(0,z-5):z+1];pos=metres(old['ours'][n]);ball=metres(old['ball']);vel=metres(old['ours_direction'][n]);enemy=metres(old['theirs'][shirt]);goal=(-54.4,0.)
            closing=sum(v*(b-a) for v,a,b in zip(vel,pos,enemy))/max(.1,dist(pos,enemy));gap=dist(pos,ball)
            records.append(dict(complete=completed,seed=g['seed'],tick=t,prior=z,shirt=n,opponent=shirt,delta=t-z,controlled=old['active']==n,
                sprint='sprint' in old['sticky'],slide=any(x['action']=='sliding' for x in prior),pressure=any(x['action']=='pressure' for x in prior),last=rows[z]['action'],
                goal_side=dist(pos,goal)<dist(enemy,goal),speed=hypot(*vel),gap=gap,closing=closing));break
    return records


def main():
    with ProcessPoolExecutor(3) as pool:rs=[r for batch in pool.map(one,[(s,p) for s in ('screen','confirm') for p in fixtures()[s]]) for r in batch]
    values={}
    for name,cases in [('some_completion',[r for r in rs if r['complete']]),('no_completion',[r for r in rs if not r['complete']])]:
        values[name]=dict(total=len(cases),counts={k:sum(r[k] for r in cases) for k in ('controlled','sprint','slide','pressure','goal_side')},
                          means={k:sum(r[k] for r in cases)/len(cases) for k in ('gap','closing','speed','delta')},last_actions=Counter(r['last'] for r in cases))
    save(OUT/'opponent-before-regain.json',dict(groups=values,records=rs));print(values,flush=True)

if __name__=='__main__':main()
