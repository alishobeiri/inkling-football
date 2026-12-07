"""Measure pressure, recoveries and danger after the first changed assignment in each full game."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from match_store import load_match,save
from play_counterattack_assignment import OUT,INITIAL
from play_crowded_warning import read
from shot_preparation import metres


def after_first(game,t):
    rows=game['decisions']+[dict(state=game['final_state'])]
    s=rows[t]['state'];time_left=len(rows)-1-t
    recovered=False;streak=0;box=False;goal=False
    for row in rows[t+1:t+51]:
        q=row['state']
        if q['score']!=s['score'] or q['mode']!='normal':
            goal=q['score'][1]>s['score'][1];break
        owner=q['possession'][0]
        streak=streak+1 if owner==0 else 0
        if owner==1:
            x,y=metres(q['ball']);box|=x<-37.9 and abs(y)<20.16
        if streak>=3:
            recovered=True;break
    end=rows[t+min(150,time_left)]['state']['score']
    return dict(secured=recovered,box_or_goal=box or goal,gf=end[0]-s['score'][0],ga=end[1]-s['score'][1])


def one(job):
    seed,t,ordinary,candidate=job
    a,b=[load_match(p/f'match-{seed}.json') for p in (ordinary,candidate)]
    r=b['decisions'][t];tag=r['counterattack_assignment']
    assert r['state']==a['decisions'][t]['state'] and tag['original']==a['decisions'][t]['reply']
    return dict(seed=seed,tick=t,remaining=len(a['decisions'])-t,role=tag,current=after_first(a,t),challenger=after_first(b,t))


def main():
    report={}
    for stage in ('screen','confirmation'):
        if not (OUT/(stage+'.json')).exists():continue
        pairs=read(OUT/(stage+'.json'))['pairs']
        jobs=[]
        for r in pairs:
            if r['first'] is None:continue
            p=next(OUT.glob(f"{stage}-*/challenger/match-{r['seed']}.json"))
            old=(INITIAL if stage=='screen' else OUT)/p.parent.parent.name/'current'
            assert len(read(old/'verified-decisions.json'))==len(read(p.parent/'verified-decisions.json'))==20
            jobs.append((r['seed'],r['first'],old,p.parent))
        with ProcessPoolExecutor(2) as pool:cases=list(pool.map(one,jobs))
        totals={a:{k:sum(r[a][k] for r in cases if r['remaining']>=(150 if k in ('gf','ga') else 50))
                   for k in ('secured','box_or_goal','gf','ga')} for a in ('current','challenger')}
        report[stage]=dict(changed_fixtures=len(cases),five_seconds=sum(r['remaining']>=50 for r in cases),
                           fifteen_seconds=sum(r['remaining']>=150 for r in cases),totals=totals,cases=cases)
        print(stage,totals,flush=True)
    save(OUT/'first-changed-assignments.json',report)


if __name__=='__main__':main()
