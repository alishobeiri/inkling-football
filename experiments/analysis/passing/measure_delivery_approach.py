"""Fit step responses to actual held directions and sprints on distinct full hard games."""
from concurrent.futures import ProcessPoolExecutor
from math import dist
import numpy as np
from audit_contested_first_touches import sources
from delivery_approach import displacement,movement,vector
from lead_reception import dot
from match_store import load_match,save
from play_crowded_warning import read
from shot_preparation import metres
from trace_wide_deliveries import OUT


def examples(path):
    game=load_match(path);rs=game['decisions'];result={3:[],6:[]}
    for t in range(1,len(rs)-6,3):
        r=rs[t];s=r['state'];n=s['active'];key=r['reply']
        if not n or s['mode']!='normal' or s['possession'][0]==0 or s['ball'][0]>=0:continue
        motion=movement(s,key)
        if not motion:continue
        x,u,v,lateral=vector(s,key);pos=metres(s['ours'][n]);velocity=metres(s['ours_direction'][n])
        for h in result:
            after=rs[t+h]['state']
            # The command is observed throughout the window, including when the player releases sprint.
            if after['active']!=n or after['mode']!='normal' or after['score']!=s['score']:continue
            if any(a['state']['active']!=n or a['state']['mode']!='normal' or a['state']['possession'][0]==0 or
                   movement(a['state'],a['reply'])!=motion for a in rs[t+1:t+h]):continue
            end=metres(after['ours'][n]);d=(end[0]-pos[0],end[1]-pos[1])
            sign=1 if lateral>=0 else -1
            y=[dot(d,u),sign*dot(d,v)]
            result[h].append((x,y,dist(d,(h*velocity[0],h*velocity[1])),abs(lateral)>.008))
    return result


def main():
    folder=OUT/'defender-momentum';folder.mkdir(exist_ok=True)
    ps=sources()
    data={}
    for g,paths in [('training',ps['screen']+ps['new']),('held',ps['confirmation'])]:
        with ProcessPoolExecutor(3) as pool:sample=list(pool.map(examples,paths))
        data[g]={h:[r for f in sample for r in f[h]] for h in (3,6)}
    model={};results={}
    for h,rows in data['training'].items():
        x=np.array([r[0] for r in rows]);y=np.array([r[1] for r in rows]);mask=np.array([r[3] for r in rows])
        def fit(a,b):
            return np.linalg.solve(a.T@a+2*np.eye(a.shape[1]),a.T@b).tolist()
        w=np.array([fit(x,y[:,0]),fit(x[mask], y[mask,1])])
        model[str(h)]=w.tolist()
        test=data['held'][h];xx=np.array([r[0] for r in test]);yy=np.array([r[1] for r in test]);keep=np.array([r[3] for r in test])
        forecast=xx@w.T;forecast[~keep,1]=0.
        errors=np.linalg.norm(forecast-yy,axis=1)
        results[h]=dict(training=len(rows),held=len(test),median_error_m=float(np.median(errors)),
            velocity_only_median_error_m=float(np.median([r[2] for r in test])),mean_error_m=float(errors.mean()),
            velocity_only_mean_error_m=float(np.mean([r[2] for r in test])))
    save(folder/'model.json',model);save(folder/'validation.json',results)
    print(results,flush=True)


if __name__=='__main__':main()
