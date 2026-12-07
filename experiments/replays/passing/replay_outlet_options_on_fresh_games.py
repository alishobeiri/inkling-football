"""Test pass-outcome wording on fresh positions in full matches played by the promoted champion."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
from random import Random
import sqlite3
import sys

from bootstrap_support_role import wait
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from hard_demonstration_read import briefing
from hard_pass_context import show_outcomes
from lead_contact_policy import decide
from match_store import load_match, save
from measure_delivery_alternatives import OUT as FIT
from passing_targets import held_key
from phase_controls import prompt_keys
from play_crowded_warning import read
from qualify_coached_delivery import OUT as CHAMPION
from qualify_hard_demonstration_read import OUT as MATCHES
from replay_hard_game_choices import HORIZON, measures
from sampling_protocol import defense_sampler, displayed_keys, policy_id
from short_pass_projection import UNIT
from test_counterattack_outlet_context import cached_player
from wide_delivery import reconsider as cross_read

OUT = MATCHES.parent / 'fresh-pass-decisions'


def model():
    return dict(outcomes=read(FIT/'model.json')['heads'], teammate=read(FIT/'receiver-at-contact/model.json')['teammate']['heads'])


def cases(game, cfg):
    rows = game['decisions']
    with_menu = dict(game, features=dict(game['features'], hard_game_read=cfg))
    positions = {'fresh': [], 'pending': []}
    fitted = model()
    for tick in range(0,len(rows)-HORIZON,cfg['interval']):
        r=rows[tick]
        s=r['state']
        if s['ball'][0]>=0 or s['possession'] != [0,s['active']] or held_key(s) not in UNIT:
            continue
        menu=briefing(with_menu,tick,r['reply'])
        if menu is None:
            continue
        text,tag=menu
        newer,facts=show_outcomes(text,rows,tick,tag,fitted)
        if facts:
            assert set(displayed_keys(newer,prompt_keys(cfg['system']))) == set(tag['options'])
            group='pending' if 'pending' in facts else 'fresh'
            positions[group].append((tick,group,text,newer,tag))
    rng=Random(game['seed']+193713)
    chosen=[]
    for group in ('fresh','pending'):
        rng.shuffle(positions[group])
        for item in positions[group]:
            if all(abs(item[0]-t[0])>=HORIZON for t in chosen):
                chosen.append(item)
                break
    return sorted(chosen)


def replay_menus(path, label, output, make_menus, systems, outcome=measures, reference_system=None,
                 audit_opening=None, diagnostic_buttons=None, extra_buttons=None, horizon=HORIZON,
                 verify_arm=None):
    from football_loop import state
    game=load_match(path)
    result_path=output/label/path.name.replace('match-','seed-')
    openings=list(make_menus(game))
    if not openings:
        save(result_path, dict(records=[]))
        return
    fs=game['features']
    rows=game['decisions']
    cp=(path.parent/'sampler-checkpoint.txt').read_text().strip()
    db=sqlite3.connect(f'file:{CACHE.resolve()}?mode=ro',uri=True)
    @lru_cache(maxsize=8192)
    def ask(system,text):
        pid=policy_id(defense_sampler(fs,system,cp),system)
        hit=db.execute('SELECT result FROM decisions WHERE policy=? AND observation=?',(pid,text)).fetchone()
        if hit:return json.loads(hit[0])['key']
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())

    def choose(prompt):
        return ask(prompt[0]['content'],prompt[1]['content'])

    out=[]
    try:
        with simulator_slot():
            env, keys, ids=setup(game,path)
            try:
                cursor=0
                raw=env.reset()[0]
                for tick,group,plain,review,tag in openings:
                    for r in rows[cursor:tick]:
                        raw=env.step(ids[r['action']])[0][0]
                    cursor=tick
                    s=rows[tick]['state']
                    assert state(raw,12,fs)==s
                    snap=env.get_state()
                    audit={}
                    if audit_opening is not None:
                        audit=audit_opening(env,snap,s,fs,keys,ids,tag)
                        env.set_state(snap)
                    choices=dict(usual=rows[tick]['reply'])
                    if diagnostic_buttons is None:
                        choices.update(basic=ask(systems[0],plain),valued=ask(systems[1],review))
                    else:
                        choices.update(diagnostic_buttons(tag) if callable(diagnostic_buttons) else diagnostic_buttons)
                    if extra_buttons is not None:
                        choices.update(extra_buttons(tag) if callable(extra_buttons) else extra_buttons)
                    if reference_system is not None:
                        choices['uncoached']=ask(reference_system,plain)
                    for name,(system,text) in tag.get('comparison_prompts',{}).items():
                        assert name not in choices
                        choices[name]=ask(system,text)
                    assert all(k in tag['options'] for k in choices.values())
                    arms={}
                    for first in dict.fromkeys(choices.values()):
                        env.set_state(snap)
                        raw=env.unwrapped.observation()[0]
                        history=rows[:tick]
                        live=dict(game,decisions=history)
                        future=[]
                        buttons=[]
                        for i in range(tick,tick+horizon):
                            z=state(raw,12,fs)
                            row=dict(frame=i,state=z)
                            history.append(row)
                            if first==choices['usual']:
                                assert z==rows[i]['state']
                                key=rows[i]['reply']
                            else:
                                key=decide(live,i,choose)
                                key=cross_read(live,i,key,choose)
                                if 'hard_game_read' in fs:
                                    from hard_demonstration_read import reconsider
                                    key=reconsider(live,i,key,choose)
                                if 'carrier_under_pressure' in fs:
                                    from carrier_under_pressure import reconsider
                                    key=reconsider(live,i,key,choose)
                                if 'first_defender_at_loss' in fs:
                                    from first_defender_at_loss import reconsider
                                    key=reconsider(live,i,key,choose)
                                if 'central_carry_cover' in fs:
                                    from central_carry_cover import reconsider
                                    key=reconsider(live,i,key,choose)
                                if 'long_carry_screen' in fs:
                                    from long_carry_screen import reconsider
                                    key=reconsider(live,i,key,choose)
                                if 'defensive_demonstration_context' in fs:
                                    from defensive_demonstration_context import reconsider
                                    key=reconsider(live,i,key,choose)
                                if 'central_runner_cross' in fs:
                                    from central_runner_cross import reconsider
                                    key=reconsider(live,i,key,choose)
                                if 'unranked_defender_options' in fs:
                                    from unranked_defender_options import reconsider
                                    key=reconsider(live,i,key,choose)
                                if i==tick:
                                    assert key==choices['usual']
                                    key=first
                            row.update(reply=key,action=keys[key])
                            raw=env.step(ids[row['action']])[0][0]
                            buttons.append(key)
                            future.append(state(raw,12,fs))
                        env.set_state(snap)
                        arms[first]=dict(outcomes=outcome(future,s),buttons=''.join(buttons),end=state_hash(future[-1]))
                        if verify_arm is None:
                            for key,expected in zip(buttons,future,strict=True):
                                raw=env.step(ids[keys[key]])[0][0]
                                assert state(raw,12,fs)==expected
                        else:
                            arms[first]['contact']=verify_arm(env,fs,keys,ids,buttons,future,tag)
                    record=dict(seed=game['seed'],tick=tick,kind=group,choices=choices,arms=arms)
                    if audit_opening is not None:
                        record.update(tag=tag,audit=audit)
                    elif verify_arm is not None:
                        record['tag']=tag
                    out.append(record)
                    env.set_state(snap)
                    raw=env.unwrapped.observation()[0]
            finally:
                env.close()
    finally:
        db.close()
    save(result_path,dict(records=out))


def engine(path,label):
    cfg=read(MATCHES/'design.json')['context']
    replay_menus(path,label,OUT,lambda game:cases(game,cfg),(cfg['system'],cfg['system']))


def main():
    OUT.mkdir(exist_ok=True)
    plan=read(MATCHES/'design.json')['screen']
    frozen_json(OUT/'design.json',dict(seeds=plan,seconds=HORIZON/10,
        method='Sample up to one fresh pass and one apparently pending request per fixture, uniformly within category with a prespecified seed and disjoint windows. Include every result from forty current-arm games. Compare usual actions with a high-confidence hard alternative and the same two buttons describing measured pass probabilities or elapsed time since the last pass button. Each follow-up uses the same promoted player. Check every native state and all hosted choices.'))
    cache=cached_player(CHAMPION/'player')
    all_rows=[]
    try:
        for block,seeds in enumerate(plan,1):
            folder=MATCHES/f'screen-{block}'/'current'
            wait(folder/'verified-decisions.json')
            assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
            all_rows.extend(collect([folder/f'match-{s}.json' for s in seeds], 'held',cache,OUT,__file__))
    finally:
        cache.db.close()
        for specialist in cache.specialists.values():
            specialist.db.close()
    summary={}
    for group in ('fresh','pending','all'):
        rs=[r for r in all_rows if group=='all' or r['kind']==group]
        by_arm={}
        for arm in ('usual','basic','valued'):
            c=Counter()
            for r in rs:c.update(r['arms'][r['choices'][arm]]['outcomes'])
            by_arm[arm]=c
        summary[group]=dict(n=len(rs),wording_changes=sum(r['choices']['basic']!=r['choices']['valued'] for r in rs),arms=by_arm)
    save(OUT/'summary.json',summary)
    print(summary,flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:engine(Path(sys.argv[2]),sys.argv[3])
    else:main()
