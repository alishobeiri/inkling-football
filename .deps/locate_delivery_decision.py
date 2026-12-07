"""Find how early the passer could act when none of the eligible deliveries got through."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from math import dist
from match_store import load_match,save
from measure_delivery_alternatives import OUT,fixtures
from pass_delivery_value import BUTTONS,eligible
from play_crowded_warning import read
from shot_preparation import metres


def one(job):
    stage,path=job;g=load_match(path);rows=g['decisions'];result=[]
    for r in read(OUT/stage/path.name)['records']:
        t=r['tick'];s=rows[t]['state'];n=s['active'];geom=r['routes'];org=r['original']
        options=[k for k in BUTTONS if k==org or k in geom and not geom[k]['offside'] and (k!='h' or geom[k]['gain']>=5 and geom[k]['shirt']!=0)]
        if any(r['arms'][k]['next_touch'] and r['arms'][k]['next_touch'][0]==0 for k in options):continue
        hold=0
        for j in range(t,-1,-1):
            q=rows[j]['state']
            if q['mode']!='normal' or q['score']!=s['score'] or q['active']!=n or q['possession']!=s['possession']:break
            hold+=1
        candidate=[]
        for lag in (3,5,8):
            if hold<=lag or not eligible(rows,t-lag,org):continue
            j=t-lag;q=rows[j]['state'];origin=metres(q['ours'][n]);space=min(dist(origin,metres(v)) for v,on in zip(q['theirs'],q['theirs_active']) if on)
            candidate.append(dict(lag=lag,prior=rows[j]['reply'],room=round(space,2)))
        prev=rows[t-hold]['state'] if t>=hold else None
        source='unresolved'
        for j in range(t-hold,max(-1,t-hold-50),-1):
            q=rows[j]['state']
            if q['mode']!='normal' or q['score']!=s['score']:
                source='restart';break
            side,who=q['possession']
            if side!=-1:
                source='opponent' if side==1 else ('same_player' if who==n else 'teammate')
                break
        result.append(dict(seed=g['seed'],tick=t,shirt=n,hold=hold,eligible_earlier=candidate,
                           previous=prev['possession'] if prev else None,source=source,all_failed_to_kick=not any(r['arms'][k]['kicked'] for k in options)))
    return result


def main():
    jobs=[(s,p) for s in ('screen','confirm') for p in fixtures()[s]]
    with ProcessPoolExecutor(3) as pool:rs=[r for batch in pool.map(one,jobs) for r in batch]
    counts={}
    for name,cases in [('all',rs),('no_kick',[r for r in rs if r['all_failed_to_kick']])]:
        summary=Counter(total=len(cases),just_gained=sum(r['hold']<=3 for r in cases))
        summary.update('recent_from_'+r['source'] for r in cases if r['hold']<=3)
        for lag in (3,5,8):
            options=[p for r in cases for p in r['eligible_earlier'] if p['lag']==lag];summary['eligible_'+str(lag)]=len(options);summary['at_least_2m_'+str(lag)]=sum(p['room']>=2 for p in options)
        counts[name]=summary
    save(OUT/'earlier-control.json',dict(counts=counts,records=rs));print(counts,flush=True)

if __name__=='__main__':main()
