"""Fill all first-action counterfactuals from the same hard-game observation."""
from functools import lru_cache
from pathlib import Path
import json
import sqlite3
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from fit_counterattack_exposure import OUT as STUDY
from lead_contact_policy import decide
from match_store import load_match,save
from play_crowded_warning import read
from probe_incoming_receiver_policy import starts
from receipt_field_value import features as state_features,scores
from sampling_protocol import policy_id,defense_sampler
from study_second_defender import OUT as DEFENSE,files
from test_counterattack_outlet_context import OUT as RISK,groups,cached_player
from test_first_touch_pass_or_carry import OUT as PLAIN,offer

OUT=STUDY/'first-touch-action-returns'


def collect_known(seed,group):
    by_tick={}
    for folder,pattern in [(PLAIN,'group-*'),(RISK,'replayed') ] if group=='train' else [(RISK,'separate')] if group=='check' else []:
        for path in folder.glob(pattern+f'/seed-{seed}.json'):
            for r in read(path)['records']:
                arms=by_tick.setdefault(r['tick'],{})
                for a in r['arms'].values():
                    button=a['buttons'][0]
                    if button in arms:assert arms[button]==a
                    arms[button]=a
    return by_tick


def engine(path,group):
    from football_loop import state
    g=load_match(path);rs=g['decisions'];fs=g['features'];seed=g['seed']
    critic=read(DEFENSE/'five-second-value/critic.json')
    cp=(path.parent/'sampler-checkpoint.txt').read_text().strip()
    db=sqlite3.connect(f'file:{CACHE.resolve()}?mode=ro',uri=True)
    @lru_cache(maxsize=8192)
    def ask(system,text):
        pol=policy_id(defense_sampler(fs,system,cp),system)
        found=db.execute('SELECT result FROM decisions WHERE policy=? AND observation=?',(pol,text)).fetchone()
        if found:return json.loads(found[0])['key']
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def choose(messages):return ask(messages[0]['content'],messages[1]['content'])
    known=collect_known(seed,group);records=[]
    try:
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                obs=env.reset()[0];cursor=0
                for t,(situation,tag) in starts(rs,seed,{},offer,False):
                    for r in rs[cursor:t]:obs=env.step(ids[r['action']])[0][0]
                    initial=rs[t]['state'];assert state(obs,12,fs)==initial
                    cursor=t;snap=env.get_state();arms={}
                    for button in tag['options']:
                        env.set_state(snap);raw=env.unwrapped.observation()[0];history=rs[:t];buttons=[]
                        old=known.get(t,{}).get(button)
                        live=True;loss=False;outlet=False;advanced=False
                        for j in range(150):
                            tick=t+j
                            if button==tag['original']:
                                k=rs[tick]['reply']
                            elif old:
                                k=old['buttons'][j]
                            else:
                                before=state(raw,12,fs)
                                row=dict(frame=tick,state=before);history.append(row)
                                k=decide(dict(g,decisions=history),tick,choose)
                                if j==0:
                                    assert k==tag['original']
                                    k=button
                                row.update(reply=k,action=keys[k])
                            buttons.append(k);raw=env.step(ids[keys[k]])[0][0]
                            if live and j<50:
                                q=state(raw,12,fs);side,shirt=q['possession']
                                if q['mode']!='normal' or q['score']!=initial['score']:live=False
                                elif side==1:loss=q['ball'][0]<0;live=False
                                elif side==0:
                                    outlet|=shirt!=initial['active']
                                    advanced|=(q['ball'][0]-initial['ball'][0])*54.4>=8
                            if j==49:five=state(raw,12,fs)
                        final=state(raw,12,fs)
                        if button==tag['original']:assert final==rs[t+150]['state']
                        else:
                            env.set_state(snap)
                            for k in buttons:raw=env.step(ids[keys[k]])[0][0]
                            assert state(raw,12,fs)==final
                        gf,ga=[a-b for a,b in zip(final['score'],initial['score'])]
                        arm=dict(buttons=''.join(buttons),end_hash=state_hash(final),gf=gf,ga=ga,
                                 advanced=advanced,own_half_loss=loss,outlet=outlet)
                        if old:assert all(arm[k]==old[k] for k in arm)
                        arm.update(v5=scores(state_features(five),critic),v15=scores(state_features(final),critic),
                                   delta5=[a-b for a,b in zip(five['score'],initial['score'])])
                        arms[button]=arm
                    records.append(dict(seed=seed,tick=t,tag=tag,arms=arms))
                    env.set_state(snap);obs=env.unwrapped.observation()[0]
            finally:env.close()
    finally:db.close()
    save(OUT/group/f'seed-{seed}.json',dict(records=records))


def sources():
    bank=groups()
    return dict(train=[p for folder in bank['replayed'] for p in sorted(folder.glob('match-*.json'))],
                check=[p for folder in bank['separate'] for p in sorted(folder.glob('match-*.json'))],
                repeat=files()['confirmation'])


def main():
    OUT.mkdir(exist_ok=True)
    stages=sources()
    assert len({p.name for ps in stages.values() for p in ps})==120
    frozen_json(OUT/'design.json',dict(seeds={k:[int(p.stem[6:]) for p in ps] for k,ps in stages.items()},
        method='Fork every button in the existing first-touch menu from identical native states. Play the frozen current Inkling policy independently for each subsequent tick. Reuse prior verified controls when available and recheck native goal, outcome and end hashes. Save actual goals over fifteen seconds plus scoring/concession estimates at five and fifteen seconds. Learn on a single forty, freeze, then evaluate distinct forties with full coverage of every menu button.'))
    for group,ps in stages.items():
        cache=cached_player(ps[0].parent)
        try:rs=collect(ps,group,cache,OUT,__file__)
        finally:
            cache.db.close()
            for p in cache.specialists.values():p.db.close()
        summary=dict(fixtures=len(ps),positions=len(rs),arms=sum(len(r['arms']) for r in rs))
        frozen_json(OUT/(group+'.json'),summary);print(group,summary,flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:engine(Path(sys.argv[2]),sys.argv[3])
    else:main()
