"""Play the full-match counterfactual with only the first changed crossing decision."""
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import sys
from time import sleep

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from first_defender_at_loss import reconsider as after_loss
from lead_contact_policy import decide
from match_analysis import score_totals
from match_store import load_match, save
from play_crowded_warning import read
from qualify_central_runner_cross import OUT as MATCHES
from sampling_protocol import defense_sampler,policy_id
from test_counterattack_outlet_context import cached_player
from wide_delivery import reconsider as defend_cross

OUT=MATCHES/'first-changed-cross-only'


def engine(path,phase):
    from football_loop import state
    game=load_match(path)
    rows=game['decisions']
    changed=[i for i,r in enumerate(rows) if (z:=r.get('central_runner_cross')) and z['original']!=r['reply']]
    assert len(changed)>=2
    tick=changed[1]
    fs=dict(game['features'])
    fs.pop('central_runner_cross')
    current=path.parent.parent/'current'
    assert fs==read(current/'features.json') and 'first_defender_at_loss' in fs
    assert not {'central_carry_cover','long_carry_screen','hard_game_read','unranked_defender_options',
                'carrier_under_pressure','defensive_demonstration_context'}.intersection(fs)
    history=[{k:v for k,v in r.items() if k!='central_runner_cross'} for r in rows[:tick]]
    live=dict(game,features=fs,decisions=history)
    cp=(current/'sampler-checkpoint.txt').read_text().strip()
    db=sqlite3.connect(f'file:{CACHE.resolve()}?mode=ro',uri=True)
    @lru_cache(8192)
    def ask(system,text):
        pid=policy_id(defense_sampler(fs,system,cp),system)
        hit=db.execute('select result from decisions where policy=? and observation=?',(pid,text)).fetchone()
        if hit:
            return json.loads(hit[0])['key']
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def choose(messages):
        return ask(messages[0]['content'],messages[1]['content'])
    buttons=[];observed=[]
    try:
        with simulator_slot():
            env,keys,ids=setup(live,path)
            try:
                raw=env.reset()[0]
                for r in history:
                    raw=env.step(ids[r['action']])[0][0]
                assert state(raw,12,fs)==rows[tick]['state']
                snap=env.get_state()
                for i in range(tick,len(rows)):
                    s=state(raw,12,fs)
                    r=dict(frame=i,state=s)
                    history.append(r)
                    k=after_loss(live,i,defend_cross(live,i,decide(live,i,choose),choose),choose)
                    if i==tick:
                        assert k==rows[tick]['central_runner_cross']['original']
                    r.update(reply=k,action=keys[k])
                    batch,_,done,_=env.step(ids[keys[k]])
                    raw=batch[0]
                    assert bool(done)==(i==len(rows)-1)
                    buttons.append(k)
                    observed.append(state(raw,12,fs))
                env.set_state(snap)
                for k,expected in zip(buttons,observed,strict=True):
                    assert state(env.step(ids[keys[k]])[0][0],12,fs)==expected
            finally:
                env.close()
    finally:
        db.close()
    result=dict(seed=game['seed'],first=changed[0],second=tick,crosses=changed,score=observed[-1]['score'],
                after_second=''.join(buttons),verified_suffix=len(observed),end=state_hash(observed[-1]))
    save(OUT/phase/path.name.replace('match-','seed-'),dict(records=[result]))


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(method=(
        'For every verified full match with a changed crossing decision, compare the ordinary player, '
        'exactly the first change followed by usual Inkling choices to the final whistle, and all '
        'crossing opportunities. For multi-change games start at the second divergence, reconstruct '
        'the first changed trajectory, call the same hosted incumbent and recheck every suffix state.')))
    outcomes={}
    for phase in ('screen','confirmation'):
        if phase=='confirmation' and not read(MATCHES/'screen.json')['passed']:
            break
        when=MATCHES/'score-after-the-crossing-choice.json'
        while not when.exists() or phase not in read(when):
            sleep(5)
        pairs=read(when)[phase]['pairs']
        multiple={p['seed'] for p in pairs if len(p['changes'])>1}
        paths=[p for p in MATCHES.glob(phase+'-*/challenger/match-*.json') if int(p.stem[6:]) in multiple]
        assert len(paths)==len(multiple)
        extra={}
        if paths:
            cache=cached_player(paths[0].parent.parent/'current')
            try:
                extra={r['seed']:r for r in collect(paths,phase,cache,OUT,__file__)}
            finally:
                cache.db.close()
                for c in cache.specialists.values():
                    c.db.close()
        table=[]
        for p in pairs:
            first=extra[p['seed']]['score'] if p['seed'] in extra else p['crossing']
            if not p['changes']:
                assert first==p['usual']
            table.append(dict(seed=p['seed'],changed=p['changes'],usual=p['usual'],first_only=first,all=p['crossing']))
        outcomes[phase]=dict(totals={k:score_totals([p[k] for p in table]) for k in ('usual','first_only','all')},games=table)
        save(OUT/'results.json',outcomes)
        print(phase,outcomes[phase]['totals'],flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
