"""Compare first free-kick buttons at matched native states, through the first receiver's next touches."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from home_free_kick import taker
from match_store import load_match, save
from measure_first_touch_kick_window import observe
from play_crowded_warning import read
from qualify_coached_delivery import OUT as CHAMPION
from qualify_own_half_outlet_evidence import OUT as PASS
from validate_pass_read_on_champion import native_contacts

OUT=PASS/'own-half-free-kicks'
HORIZON=80


def measures(future,initial):
    score=initial['score']
    actor=initial['active']
    release=None
    live=[]
    for j,s in enumerate(future,1):
        if s['score']!=score:
            break
        if release is None and s['mode']=='free_kick':
            continue
        if s['mode']!='normal':
            break
        if release is None:
            release=j
        live.append(s)
    first=next((s for s in live if s['possession'][0]>=0 and s['possession']!=[0,actor]),None)
    reserve=0
    secured=False
    advanced=False
    loss=False
    for s in live:
        side,shirt=s['possession']
        if side==1:
            loss=s['ball'][0]<0
            break
        reserve=reserve+1 if side==0 and shirt!=actor else 0
        secured |= reserve>=5
        advanced |= reserve>=5 and (s['ball'][0]-initial['ball'][0])*54.4>=8
    return dict(release=release,first_receiver=first['possession'] if first else None,
                teammate_first=bool(first and first['possession'][0]==0),secured=secured,
                advanced=advanced,own_half_loss=loss,our_possession_ticks=sum(z['possession'][0]==0 for z in live),
                their_box_entry=any(z['possession'][0]==1 and z['ball'][0]<-.7 and abs(z['ball'][1])<.24 for z in live),
                goals_for=future[-1]['score'][0]-score[0],goals_against=future[-1]['score'][1]-score[1])


def run(job):
    group,path=job
    cache=OUT/group/path.name
    if cache.exists():
        return read(cache)
    api=observe()
    from football_loop import state
    g=load_match(path)
    rows,fs=g['decisions'],g['features']
    blocks=[(t,info) for t in range(len(rows)-HORIZON) if (info:=taker(rows,t))]
    records=[]
    if blocks:
        with simulator_slot(), TemporaryDirectory() as tmp:
            env,keys,ids=setup(g,path)
            log=Path(tmp)/'touch-log'
            try:
                api.football_audit_reset_pose()
                raw=env.reset()[0]
                cursor=0
                for t,info in blocks:
                    for row in rows[cursor:t]:
                        raw=env.step(ids[row['action']])[0][0]
                    cursor=t
                    initial=rows[t]['state']
                    assert state(raw,12,fs)==initial
                    snap=env.get_state()
                    usual=rows[t]['reply']
                    arms={}
                    for k in dict.fromkeys((usual,'p','l','h')):
                        env.set_state(snap)
                        assert api.football_audit_open(bytes(log))==0
                        future=[]
                        for j in range(HORIZON):
                            api.football_audit_step(j)
                            button=k if j==0 else rows[t+j]['reply']
                            raw=env.step(ids[keys[button]])[0][0]
                            future.append(state(raw,12,fs))
                        api.football_audit_open(None)
                        if k==usual:
                            assert future==[r['state'] for r in rows[t+1:t+HORIZON+1]]
                        data=measures(future,initial)
                        touches=native_contacts(log)
                        release=data['release']
                        kick=next((e for e in touches if release is not None and abs(e[0]-(release-1))<=2
                                    and e[5]==0 and e[4] in (4,5,6,8)),None)
                        if kick:
                            assert (kick[2],kick[3])==(0,info['actor'])
                        data['physical_kick']=[kick[4],kick[6],kick[0]] if kick else None
                        arms[k]=data
                    records.append(dict(seed=g['seed'],tick=t,info=info,usual=usual,arms=arms))
                    env.set_state(snap)
                    raw=env.unwrapped.observation()[0]
            finally:
                api.football_audit_open(None)
                api.football_audit_reset_pose()
                env.close()
    save(cache,records)
    return records


def totals(records,arm):
    c=Counter()
    for e in records:
        k=e['usual'] if arm=='usual' else arm
        r=e['arms'][k]
        c.update({m:r[m] for m in ('teammate_first','secured','advanced','own_half_loss','our_possession_ticks',
                                    'their_box_entry','goals_for','goals_against')})
        c['native_kick_identified']+=r['physical_kick'] is not None
    return c


def main():
    groups={name:sorted(CHAMPION.glob(name+'-*/challenger/match-*.json')) for name in ('screen','confirmation')}
    groups['new_outlet_prompt']=sorted(PASS.glob('screen-*/challenger/match-*.json'))
    assert all(len(ps)==40 for ps in groups.values()) and len({p.name for ps in groups.values() for p in ps})==120
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(groups={k:[p.name for p in ps] for k,ps in groups.items()},
        method='At every own-half free kick recognized from the controlled outfielder closest to a stationary '
        'restart with the nearest opponent at least six metres away, change only the first button. Compare '
        'the original, short pass, long pass and lob. Verify each observed taker against the native kick. '
        'Replay the same following buttons for eight seconds. Report first team to the ball, five consecutive '
        'ticks of control by a teammate before loss, sustained progress, opponent box entries, and goals. '
        'These fixed-follow-up branches test physical options before a separately reacting hosted policy.'))
    summary={}
    for name,paths in groups.items():
        (OUT/name).mkdir(exist_ok=True)
        with ProcessPoolExecutor(2) as pool:
            records=[r for batch in pool.map(run,[(name,p) for p in paths]) for r in batch]
        summary[name]=dict(positions=len(records),ordinary_buttons=Counter(r['usual'] for r in records),
            arms={a:totals(records,a) for a in ('usual','p','l','h')})
        save(OUT/'physical-results.json',summary)
        print(name,summary[name],flush=True)


if __name__=='__main__':
    main()
