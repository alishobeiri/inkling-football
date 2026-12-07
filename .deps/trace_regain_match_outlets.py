"""Check what the first button physically does and who next controls the ball on each terminal branch."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep

from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from finish_regain_pass_or_carry import OUT
from match_store import load_match,save
from measure_delivery_alternatives import FUNCTIONS
from measure_first_touch_kick_window import observe,phase,PHASES
from play_crowded_warning import read
from score_regain_match_policy import all_paths
from verify_forward_outlet_contacts import contacts

DEST=OUT/'native-outlets'


def record(job):
    group,path=job
    dest=DEST/group/path.name
    if dest.is_file():return
    rs=read(OUT/group/path.name.replace('match-','seed-'))['records']
    if not rs:
        save(dest,[]);return
    api=observe()
    from football_loop import state
    game=load_match(path);rows=game['decisions'];r,=rs
    t=r['tick'];tag=r['tag'];expected=rows[t]['state']
    with simulator_slot(),TemporaryDirectory() as tmp:
        env,keys,ids=setup(game,path)
        try:
            api.football_audit_reset_pose();raw=env.reset()[0]
            for row in rows[:t]:raw=env.step(ids[row['action']])[0][0]
            assert state(raw,12,game['features'])==expected
            motion=PHASES[phase(api,tag['actor'])[0]];snap=env.get_state();arms={}
            for name,k in [('pass',tag['passing']),('carry',tag['carry'])]:
                env.set_state(snap)
                parent=k==tag['original']
                sequence=''.join(row['reply'] for row in rows[t:t+50]) if parent else r['buttons'][:50]
                assert sequence[0]==k
                log=Path(tmp)/(name+'.log');assert api.football_audit_open(bytes(log))==0
                end=50;receiver=None;lost=None;progress=False;next_control=None
                try:
                    for j,key in enumerate(sequence):
                        api.football_audit_step(j);raw=env.step(ids[keys[key]])[0][0]
                        if parent:assert state(raw,12,game['features'])==rows[t+j+1]['state']
                        if j>=end:continue
                        if raw['game_mode']!=0 or list(raw['score'])!=expected['score']:
                            end=j+1;continue
                        side=int(raw['ball_owned_team']);shirt=int(raw['ball_owned_player'])
                        if next_control is None and side!=-1 and (side==1 or shirt!=tag['actor']):
                            next_control=[side,shirt,j+1]
                        if side==1 and lost is None:lost=[shirt,j+1,float(raw['ball'][0])<0]
                        if side==0 and lost is None:
                            progress|=float(raw['ball'][0])-expected['ball'][0]>=8/54.4
                            if shirt!=tag['actor'] and receiver is None:receiver=shirt
                finally:api.football_audit_open(None)
                assert list(raw['score'])==r['short']['50'][0 if parent else 1]
                native=contacts(log,tag['actor'],end,FUNCTIONS[tag['passing']])
                arms[name]=dict(requested=k,first_owner=next_control,teammate_before_loss=receiver,loss=lost,
                    advanced=bool(progress),kick=native['kick'],first_after_kick=native['after_kick'])
        finally:api.football_audit_reset_pose();env.close()
    save(dest,[dict(seed=r['seed'],tick=t,forecast=tag['receiver'],kick_chance=tag['kick_chance'],
                    phase=motion,pass_key=tag['passing'],arms=arms)])


def main():
    DEST.mkdir(exist_ok=True)
    paths=all_paths()
    for group in paths:(DEST/group).mkdir(exist_ok=True)
    jobs=[(g,p) for g,ps in paths.items() for p in ps];pending=set(jobs)
    last=monotonic()
    with ProcessPoolExecutor(2) as pool:
        while pending:
            ready=sorted((g,p) for g,p in pending if (OUT/g/p.name.replace('match-','seed-')).is_file())
            if ready:
                list(pool.map(record,ready));pending.difference_update(ready);last=monotonic()
            elif monotonic()-last>3600:raise TimeoutError('No terminal rollouts became available for an hour')
            else:sleep(5)
    groups={'training':('train','replayed','separate'),'held':('validation','confirmation','reserved')}
    summaries={}
    for group,stages in groups.items():
        counts=Counter();labels={}
        for stage in stages:
            for f in (DEST/stage).glob('match-*.json'):
                for r in read(f):
                    a=r['arms']['pass'];k=a['kick'];e=a['first_after_kick'];counts['requests']+=1
                    counts['physical_kicks']+=bool(k);counts['native_target_recorded']+=bool(k and k['target'] is not None)
                    counts['forecast_was_native_target']+=bool(k and k['target']==r['forecast'])
                    counts['named_teammate_first_contact']+=bool(e and e['side']==0 and e['shirt']==r['forecast'])
                    counts['any_teammate_first_contact']+=bool(e and e['side']==0)
                    counts['opponent_first_contact']+=bool(e and e['side']==1)
                    for role,arm in r['arms'].items():
                        stats=labels.setdefault(role,Counter())
                        stats.update(teammate=arm['teammate_before_loss'] is not None,
                            turnover_in_own_half=bool(arm['loss'] and arm['loss'][2]),advanced=arm['advanced'])
        summaries[group]=dict(delivery=counts,first_five_seconds=labels)
    save(DEST/'report.json',summaries);print(summaries,flush=True)


if __name__=='__main__':
    main()
