"""Replay wide deliveries and record the player who physically gets to the ball first."""
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_contested_first_touches import sources as selected
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from fit_incoming_receiver import sources as historical
from match_store import load_match, save
from measure_first_touch_kick_window import observe
from play_crowded_warning import read
from shot_preparation import metres
from study_second_defender import LEDGER
from wide_delivery import release

OUT=LEDGER/'defending-wide-deliveries'


def groups():
    old=historical(); current=selected()
    # Reserve the current player's 120 games, including all recently reviewed goals, for an explicit transfer check.
    return {'train':old['train']+old['tune'], 'validation':old['held'], 'current':sum(current.values(),[])}


def trace(job):
    group, path=job
    dest=OUT/group/path.name
    if dest.exists():
        return
    api=observe()
    from football_loop import state
    g=load_match(path)
    rs=g['decisions']
    cases=[(t,f) for t in range(1,len(rs)-45) if (f:=release(rs,t))]
    if not cases:
        save(dest,[])
        return
    records=[]
    with simulator_slot(), TemporaryDirectory() as tmp:
        env,keys,ids=setup(g,path)
        log=Path(tmp)/'contacts'
        try:
            api.football_audit_reset_pose()
            raw=env.reset()[0]
            assert api.football_audit_open(bytes(log))==0
            anchors={t for t,_ in cases}
            for t in range(cases[-1][0]+45):
                if t in anchors:
                    assert state(raw,12,g['features'])==rs[t]['state']
                api.football_audit_step(t)
                raw=env.step(ids[rs[t]['action']])[0][0]
            assert state(raw,12,g['features'])==rs[t+1]['state']
        finally:
            api.football_audit_open(None)
            api.football_audit_reset_pose()
            env.close()
        touches=[]
        for line in log.read_text().splitlines():
            tag,*fields=line.split()
            if tag=='T':
                step,ms,side,n,anim,kind=map(int,fields)
                touches.append((step,ms,side,n,anim,kind))
        frames=[a[0] for a in touches]
        for t,f in cases:
            s=rs[t]['state']
            live=next((i for i in range(t+1,t+45) if rs[i]['state']['mode']!='normal' or
                       rs[i]['state']['score']!=s['score']),t+45)
            # Events during step t affect observation t+1. A release recognized in t happened in step t-1.
            prior=touches[bisect_left(frames,t-2):bisect_left(frames,t)]
            kicked=next((a for a in reversed(prior) if a[2]==1 and a[4] in (4,5,6,7,8)),None)
            first=next(iter(touches[bisect_left(frames,t):bisect_left(frames,live-1)]),None)
            label=None
            if first:
                step,ms,side,n,anim,kind=first
                p=rs[step+1]['state']
                label=dict(team=side,shirt=n,time=step+1-t,contact=anim,xy=[round(a,2) for a in metres(p['ball'])])
            goal_window=rs[t:t+45]
            records.append(dict(tick=t,seed=g['seed'],**f,physically_kicked=bool(kicked),
                first=label,against=any(r['state']['score'][1]>s['score'][1] for r in goal_window),
                location=[round(a,2) for a in metres(s['ball'])],while_clean=not s['score'][1]))
    save(dest,records)


def main():
    folders=groups()
    assert len({p.name for ps in folders.values() for p in ps})==440
    OUT.mkdir(exist_ok=True)
    for name in folders:
        (OUT/name).mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(groups={k:[p.name for p in v] for k,v in folders.items()},
        method='At every observed inward-moving release from wide in our defensive third, including corners and apparent releases which prove to be dribbles or shots, replay the archived native buttons. Label the next physical touch by team, shirt, timing and location, or no touch before stoppage/4.4s. Fit the forecast on 240 historic hard games, validate on 80 different historic games, and check transfer on 120 distinct recent fixtures. Only public ball and player positions/movements at decision time can be used by the deployed context.'))
    jobs=[(k,p) for k in ('current','train','validation') for p in folders[k]]
    with ProcessPoolExecutor(5) as pool:
        for i,_ in enumerate(pool.map(trace,jobs,chunksize=1),1):
            if i%50==0:
                print('Verified wide deliveries in',i,'fixtures',flush=True)
    result={}
    for g in folders:
        a=[r for p in (OUT/g).glob('match-*.json') for r in read(p)]
        result[g]=dict(releases=len(a),kicks=sum(r['physically_kicked'] for r in a),corners=sum(r['corner'] for r in a),
                       contact=Counter('unclaimed' if not r['first'] else ('ours','theirs')[r['first']['team']] for r in a),
                       goals_against_within_window=sum(r['against'] for r in a))
    save(OUT/'touches.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()
