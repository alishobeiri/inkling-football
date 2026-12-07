"""Give Inkling live geometry when its normal field observation only lists two demonstrated actions."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
from random import Random
import sqlite3
import sys

from audit_defensive_demonstrations import OUT as AUDIT
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from defensive_demonstration_context import offer
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from first_defender_at_loss import reconsider as turnover
from lead_contact_policy import decide
from match_store import load_match, save
from measure_first_defender_action_values import MATCHES,FRESH,OUT as VALUES
from play_crowded_warning import read
from qualify_inkling import file_hash
from replay_first_defender_at_loss import outcomes
from replay_hard_game_choices import HORIZON
from sampling_protocol import defense_sampler,policy_id
from test_counterattack_outlet_context import cached_player
from wide_delivery import reconsider as cross

OUT=AUDIT/'one-view-or-updates-during-the-carry'
MODES=('one_view','updated_view')


def openings(game):
    rows=game['decisions']
    selected=[]; seen=False;previous=None
    for i,r in enumerate(rows[:-HORIZON]):
        s=r['state'];p=s['possession']
        if s['score'][1]:
            break
        if s['mode']!='normal' or p[0]!=1:
            previous=None;seen=False
            continue
        if p[1]!=previous:
            seen=False
        previous=p[1]
        if not seen and i%4==0 and offer(game,i,r['reply']):
            selected.append(i);seen=True
    Random(811724+game['seed']).shuffle(selected)
    keep=[]
    for t in selected:
        if all(abs(t-i)>=HORIZON for i in keep):
            keep.append(t)
        if len(keep)==2:
            break
    return sorted(keep)


def engine(path,group):
    from football_loop import state
    g=load_match(path);fs=g['features'];rows=g['decisions']
    assert file_hash(path.parent/'features.json')==file_hash(MATCHES/'player/features.json')
    assert 'first_defender_at_loss' in fs and not {'carrier_under_pressure','hard_game_read','central_carry_cover','long_carry_screen'}.intersection(fs)
    starts=openings(g)
    dest=OUT/group/path.name.replace('match-','seed-')
    if not starts:
        save(dest,dict(records=[]))
        return
    modes=MODES if group=='screen' else [read(OUT/'chosen.json')['mode']]
    cp=(path.parent/'sampler-checkpoint.txt').read_text().strip()
    db=sqlite3.connect(f'file:{CACHE.resolve()}?mode=ro',uri=True)
    @lru_cache(8192)
    def ask(system,text):
        policy=policy_id(defense_sampler(fs,system,cp),system)
        hit=db.execute('select result from decisions where policy=? and observation=?',(policy,text)).fetchone()
        if hit:
            return json.loads(hit[0])['key']
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def choose(msg):
        return ask(msg[0]['content'],msg[1]['content'])
    result=[]
    try:
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0];cursor=0
                for t in starts:
                    for row in rows[cursor:t]:
                        raw=env.step(ids[row['action']])[0][0]
                    cursor=t
                    initial=rows[t]['state']
                    assert state(raw,12,fs)==initial
                    snap=env.get_state();arms={}
                    for mode in ('usual',*modes):
                        env.set_state(snap)
                        raw=env.unwrapped.observation()[0];hist=rows[:t];live=dict(g,decisions=hist)
                        same=True;carrier_active=True;buttons=[];future=[];offers=[]
                        for age in range(HORIZON):
                            i=t+age;s=state(raw,12,fs)
                            if same:
                                assert s==rows[i]['state']
                                row=dict(rows[i]);hist.append(row);ordinary=row['reply']
                            else:
                                row=dict(frame=i,state=s);hist.append(row)
                                ordinary=turnover(live,i,cross(live,i,decide(live,i,choose),choose),choose)
                            key=ordinary
                            carrier_active=carrier_active and s['mode']=='normal' and s['possession']==initial['possession']
                            show=age==0 or (mode=='updated_view' and age<=16 and age%4==0 and carrier_active)
                            if mode!='usual' and show:
                                available=offer(live,i,ordinary)
                                if age==0:
                                    assert available
                                if available:
                                    sysmsg,plain,detailed,tag=available
                                    assert ask(sysmsg,plain)==ordinary
                                    key=ask(sysmsg,detailed)
                                    offers.append(dict(age=age,original=ordinary,picked=key,suggested=tag['options']))
                            assert key in keys
                            same=same and key==rows[i]['reply']
                            row.update(reply=key,action=keys[key]);buttons.append(key)
                            raw=env.step(ids[keys[key]])[0][0];future.append(state(raw,12,fs))
                        if mode=='usual':
                            assert future==[r['state'] for r in rows[t+1:t+HORIZON+1]]
                        env.set_state(snap)
                        for b,z in zip(buttons,future,strict=True):
                            assert state(env.step(ids[keys[b]])[0][0],12,fs)==z
                        arms[mode]=dict(buttons=''.join(buttons),end=state_hash(future[-1]),
                            outcomes=outcomes(future,initial),offers=offers)
                    if len(modes)==2:
                        assert arms[modes[0]]['offers'][0]==arms[modes[1]]['offers'][0]
                    result.append(dict(seed=g['seed'],tick=t,arms=arms))
                    env.set_state(snap);raw=env.unwrapped.observation()[0]
            finally:
                env.close()
    finally:
        db.close()
    save(dest,dict(records=result))


def main():
    OUT.mkdir(exist_ok=True)
    groups={g:read(VALUES/'design.json')[g] for g in ('screen','confirmation','fresh')}
    frozen_json(OUT/'design.json',dict(groups=groups,feature_sha256=file_hash(MATCHES/'player/features.json'),
        method=('Sample up to two nonoverlapping opportunities in each verified current-player hard game. '
        'Use the first eligible ordinary two-button recommendation in each continuous carrier possession '
        'on the four-tick clock, within 45 m of our goal line and 18 m of the controlled defender. '
        'Compare the normal observation, adding live geometry once, or also refreshing it up to four '
        'times at 0.4 s intervals during the same carry. Use the exact original system, trained weights, '
        'decoder and two suggestions on each invocation. Verify its ordinary answer before each changed '
        'description. The original action universe remains available. Replay all resulting states twice. '
        'Pick one treatment on the first forty; require at least five changed windows, no extra concessions '
        'or worse goal difference, and either fewer goals conceded or more regains with no more box '
        'entries on each of three sets.')))
    report={};chosen=None
    for group,blocks in groups.items():
        records=[];cache=cached_player(MATCHES/'player')
        try:
            for i,seeds in enumerate(blocks,1):
                folder=FRESH/f'block-{i}' if group=='fresh' else MATCHES/f'{group}-{i}'/'challenger'
                assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
                records.extend(collect([folder/f'match-{s}.json' for s in seeds],group,cache,OUT,__file__))
        finally:
            cache.db.close()
            for c in cache.specialists.values():
                c.db.close()
        totals={}
        for mode in ('usual',*(MODES if group=='screen' else [chosen])):
            z=Counter()
            for r in records:
                a=r['arms'][mode]
                z.update(a['outcomes']);z['changes']+=a['buttons']!=r['arms']['usual']['buttons']
                z['views']+=len(a['offers']);z['unlisted_buttons']+=sum(v['picked'] not in v['suggested'] for v in a['offers'])
            totals[mode]=z
        def passes(k):
            a,b=totals['usual'],totals[k]
            return (b['changes']>=5 and b['goals_against']<=a['goals_against']
                and b['goals_for']-b['goals_against']>=a['goals_for']-a['goals_against'] and
                (b['goals_against']<a['goals_against'] or
                 (b['stable_regain_by_8s']>a['stable_regain_by_8s'] and b['box_before_regain']<=a['box_before_regain'])))
        if group=='screen':
            passing=[k for k in MODES if passes(k)]
            chosen=max(passing,key=lambda k:(-totals[k]['goals_against'],totals[k]['goals_for'],
                totals[k]['stable_regain_by_8s'],-totals[k]['box_before_regain'])) if passing else None
            frozen_json(OUT/'chosen.json',dict(mode=chosen))
        passed=bool(chosen and passes(chosen))
        report[group]=dict(positions=len(records),arms=totals,mode=chosen,passed=passed)
        save(OUT/'results.json',report);print(group,report[group],flush=True)
        if not passed:
            break
    save(OUT/'decision.json',dict(mode=chosen,advance=len(report)==3 and all(r['passed'] for r in report.values())))


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
