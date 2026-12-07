"""Test when one movement input could physically keep a threatened control on the pitch."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import dist

from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from finish_regain_pass_or_carry import OUT
from match_store import load_match,save
from play_crowded_warning import read
from play_regain_return_matches import LIVE
from short_pass_projection import UNIT
from shot_preparation import metres

DEST=OUT/'when-a-turn-can-still-keep-the-ball'


def gap(s):
    me=metres(s['ball'])
    return min(dist(me,metres(p)) for p,on in zip(s['theirs'],s['theirs_active']) if on)


def safe_control(rows,t,original,length):
    s=rows[t]['state'];n=s['active']
    if (t<4 or abs(t-original)<100 or s['score'][1] or s['mode']!='normal' or n==0 or
            s['possession']!=[0,n] or s['ball'][0]>=0 or rows[t-1]['state']['possession']==[0,n]):return
    if any(r['state']['mode']!='normal' or r['state']['score']!=s['score'] for r in rows[t-4:t]):return
    recent=[r['state'] for r in rows[t:t+length+1]]
    if len(recent)<=length or any(z['mode']!='normal' or z['possession'][0]==1 for z in recent):return
    if recent[-1]['possession'][0]!=0:return
    ref=rows[original]['state']
    return (4*(n!=ref['active'])+abs(gap(s)-gap(ref))+.12*dist(metres(s['ball']),metres(ref['ball'])),t)


def simulate(job):
    from football_loop import state
    path,event=job;dest=DEST/path.name
    if dest.is_file():return read(dest)
    game=load_match(path);rows=game['decisions'];fs=game['features']
    end=event['origin_tick'];receipt=end-event['ticks']+1
    # Go past the first actual opponent control after the last recorded ownership.
    lost=next((i for i in range(end+1,len(rows)) if rows[i]['state']['possession'][0]==1),None)
    if lost is None or lost-end>60:
        result=dict(seed=game['seed'],excluded='no nearby opponent control');save(dest,result);return result
    length=lost-receipt+5
    matched=[value for t in range(4,len(rows)-length) if (value:=safe_control(rows,t,receipt,length)) is not None]
    cases={'loss':receipt}
    if matched:cases['retained']=min(matched)[1]
    if any(t<4 for t in cases.values()):raise ValueError(cases)
    pairs=defaultdict(dict)
    with simulator_slot():
        env,keys,ids=setup(game,path)
        try:
            raw=env.reset()[0];cursor=0
            for role,t in sorted(cases.items(),key=lambda r:r[1]):
                for i in range(cursor,t-4):raw=env.step(ids[rows[i]['action']])[0][0]
                cursor=t-4
                assert state(raw,12,fs)==rows[cursor]['state']
                base=env.get_state()
                for offset in (-4,-2,0):
                    begin=t+offset
                    if any(r['state']['mode']!='normal' or r['state']['score']!=rows[t]['state']['score'] for r in rows[begin:t]):
                        continue
                    env.set_state(base)
                    for i in range(cursor,begin):env.step(ids[rows[i]['action']])
                    snap=env.get_state()
                    def play(k):
                        env.set_state(snap);lost=False;gained=False;final_side=None
                        for i in range(begin,t+length):
                            act=keys[k] if i==begin and k is not None else rows[i]['action']
                            raw=env.step(ids[act])[0][0]
                            if k is None:assert state(raw,12,fs)==rows[i+1]['state']
                            if raw['game_mode']!=0 or list(raw['score'])!=rows[begin]['state']['score']:return False
                            side=int(raw['ball_owned_team']);final_side=side
                            if i+1>=t:
                                gained|=side==0
                                if side==1:lost=True
                        return bool(gained and not lost and final_side==0)
                    ordinary=play(None)
                    assert ordinary==(role=='retained')
                    turns={k:play(k) for k in UNIT}
                    assert all(v==ordinary for k,v in turns.items() if k==rows[begin]['reply'])
                    pairs[role][offset]=dict(original=rows[begin]['reply'],kept=ordinary,turns=turns)
                env.set_state(base);raw=env.unwrapped.observation()[0]
        finally:env.close()
    result=dict(seed=game['seed'],receipt=receipt,length=length,positions=cases,branches=pairs)
    save(dest,result);return result


def main():
    DEST.mkdir(exist_ok=True)
    audit=read(OUT/'first-concessions-in-new-fixtures.json')
    paths={int(f.stem[6:]):f for trial in ('recurring','while-level-or-behind')
           for f in (LIVE/trial).glob('screen-*/current/match-*.json')}
    jobs=[(paths[g['seed']],g['first']) for g in audit['all_fixtures'] if g['first'] and
          g['first']['origin']=='own_half_turnover' and g['first']['player']>0]
    with ProcessPoolExecutor(3) as pool:games=list(pool.map(simulate,jobs))
    stats=defaultdict(Counter);fixed=defaultdict(Counter)
    for game in games:
        for role,cases in game.get('branches',{}).items():
            for offset,detail in cases.items():
                counts=stats[f'{role}/{offset}'];vs=detail['turns']
                counts.update(states=1,any_direction_kept=any(vs.values()),all_directions_kept=all(vs.values()),
                              at_least_one_change_of_outcome=any(v!=detail['kept'] for v in vs.values()))
                for k,v in vs.items():fixed[f'{role}/{offset}'][k]+=v
    result=dict(method='Selected last outfield possessions before a first concession and nearby retained controls in the same fixture. Change just one movement button 0.4 s before, 0.2 s before or on first control, then replay the original buttons. Kept means our team gains control, never loses it from the original receipt time, and owns the ball half a second after the original turnover. This physical reachability diagnostic has outcome-selected examples and fixed subsequent buttons. It is excluded from policy win rates.',
                eligible=len(jobs),excluded=sum('excluded' in g for g in games),summary=stats,by_button=fixed)
    save(DEST/'report.json',result);print(stats,flush=True)


if __name__=='__main__':main()
