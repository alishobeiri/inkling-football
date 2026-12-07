"""Test extra native buttons on concessions every offered first-turnover button allowed."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import sleep

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from first_defender_at_loss import turnover
from match_store import load_match, save
from measure_first_defender_action_values import OUT as BRANCHES, MATCHES, FRESH
from play_crowded_warning import read
from probe_pressure_before_cross import rollout
from replay_hard_game_choices import HORIZON

OUT = BRANCHES/'native-pressure-after-all-offered-buttons-concede'


def selected(file):
    return [r for r in read(file)['records'] if
            all(a['outcomes']['goals_against']>0 for a in r['arms'].values())]


def extract(path,group):
    from measure_first_touch_kick_window import observe
    dest=OUT/group/path.name.replace('match-','seed-')
    records=selected(BRANCHES/group/dest.name)
    assert records
    g=load_match(path)
    rows=g['decisions']
    native=dict(g['features'],pressure={})
    api=observe()
    from football_loop import state
    cases=[]
    with simulator_slot(),TemporaryDirectory() as tmp:
        env,keys,ids=setup(dict(g,features=native),path)
        try:
            api.football_audit_reset_pose()
            raw=env.reset()[0]
            cursor=0
            for r in records:
                t=r['tick']
                for row in rows[cursor:t]:
                    raw=env.step(ids[row['action']])[0][0]
                cursor=t
                assert state(raw,12,native)==rows[t]['state']
                snap=env.get_state()
                info=turnover(rows,t)
                info.update(actor=info['active'],mate=info['helper'])
                arms={}
                for arm in ('usual','personal','teammate'):
                    env.set_state(snap)
                    expected=[]
                    def trace(states,end,touches):
                        expected.extend(state_hash(s) for s in states[1:])
                        return {}
                    a=rollout(env,api,Path(tmp)/'events',rows,t,arm,info,native,keys,ids,trace,horizon=HORIZON)
                    assert len(expected)==HORIZON
                    env.set_state(snap)
                    for age,h in enumerate(expected):
                        k=rows[t+age]['reply']
                        if arm!='usual':
                            if age==0:
                                k='c' if arm=='personal' else 'b'
                            elif age==a['release_tick']:
                                k='C' if arm=='personal' else 'B'
                        obs=env.step(ids[keys[k]])[0][0]
                        assert state_hash(state(obs,12,native))==h
                    arms[arm]={k:a[k] for k in ('ga','gf','shot','regain','release_tick','end')}
                usual=r['arms'][r['choices']['usual']]
                assert arms['usual']['ga']==usual['outcomes']['goals_against'] and arms['usual']['end']==usual['end']
                cases.append(dict(seed=g['seed'],tick=t,info=info,arms=arms))
                env.set_state(snap)
                raw=env.unwrapped.observation()[0]
        finally:
            api.football_audit_open(None)
            api.football_audit_reset_pose()
            env.close()
    save(dest,dict(records=cases))


def main():
    OUT.mkdir(exist_ok=True)
    d=read(BRANCHES/'design.json')
    groups={g:d[g] for g in ('screen','confirmation','fresh')}
    frozen_json(OUT/'design.json',dict(groups=groups,method=(
        'Retrospective mechanism check. Select all positions where every displayed first-turnover button '
        'conceded within eight seconds under fully reacting play. In the same native opening try personal '
        'Pressure or Team Pressure, held for up to six ticks and released earlier on a possession change '
        'or stoppage. Keep remaining buttons fixed to the actual archive. Verify pressure activation, '
        'release and every replayed state. An avoided goal here does not estimate a policy win rate.')))
    totals={}
    for group,blocks in groups.items():
        target=OUT/group
        target.mkdir(exist_ok=True)
        pending={s:(FRESH/f'block-{i}' if group=='fresh' else MATCHES/f'{group}-{i}'/'challenger')
                 for i,block in enumerate(blocks,1) for s in block}
        while pending:
            for seed,folder in list(pending.items()):
                p=BRANCHES/group/f'seed-{seed}.json'
                if not p.exists():
                    continue
                del pending[seed]
                if selected(p) and not (target/p.name).exists():
                    subprocess.run([str(ROOT/'.football/bin/python'),__file__,'--engine',
                                    str(folder/f'match-{seed}.json'),group],check=True)
            if pending:
                sleep(10)
        records=[r for p in sorted(target.glob('seed-*.json')) for r in read(p)['records']]
        totals[group]=dict(positions=len(records),avoided={arm:sum(r['arms'][arm]['ga']==0 for r in records)
            for arm in ('personal','teammate')})
        save(OUT/'results.json',totals)
        print(group,totals[group],flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        extract(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
