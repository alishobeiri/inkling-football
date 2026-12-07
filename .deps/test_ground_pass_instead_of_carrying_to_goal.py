"""Test the receiver's shooting position only when the usual action is to carry."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from collect_finishing_action_values import OUT
from compare_clean_defenses import frozen_json
from hard_evals import read, verified_game
from hard_finishing_evals import SYSTEM,situation
from hard_replay_evals import available_text
from match_store import save
from sampling_protocol import BALANCED_SUFFIX,MENU_SUFFIX
from show_the_receivers_next_shot import describe
from test_counterattack_outlet_context import cached_player

DEST=OUT/'square-pass-or-carry'
PROMPT=('You attack right as @. You can carry closer or pass to an onside teammate. Compare who would '
        'have the better shot after accounting for the time to receive and the defender in the passing lane. '
        'Choose the move that helps your team score.'+BALANCED_SUFFIX)


def run(phase):
    examples=read(OUT/(phase+'-examples.json'))
    folders={s:Path(g['path']) for g in read(OUT/'fixtures.json')['groups'][phase] for s in g['seeds']}
    cache=cached_player(next(iter(folders.values())))
    by_seed={}
    for r in examples:
        if r['usual'] in '123456789' and 'p' in r['options']:
            by_seed.setdefault(r['seed'],[]).append(r)
    def one(job):
        seed,rows=job
        game=verified_game(folders[seed],seed)
        results=[]
        for r in rows:
            t=r['tick'];usual=r['usual']
            state=game['decisions'][t]['state']
            card=situation(game,t)
            options=[usual,'p']
            short=available_text(card['observation'],options,SYSTEM)
            text=describe(state,short,options)
            key=cache.choose(text,PROMPT)
            assert key in options
            results.append(dict(seed=seed,tick=t,usual=usual,selected=key,observation=text))
        return results
    try:
        with ThreadPoolExecutor(5) as pool:
            votes=[r for batch in pool.map(one,by_seed.items()) for r in batch]
    finally:
        cache.db.close()
        for s in cache.specialists.values():s.db.close()
    index={(r['seed'],r['tick']):r['selected'] for r in votes}
    by_policy={k:Counter() for k in ('usual','always_pass_when_offered','hosted')}
    for r in examples:
        position=(r['seed'],r['tick']);usual=r['usual']
        for policy,key in [('usual',usual),('always_pass_when_offered','p' if position in index else usual),
                           ('hosted',index.get(position,usual))]:
            by_policy[policy].update(r['options'][key]['outcomes'])
    a,always,b=by_policy.values()
    passes=sum(r['selected']=='p' for r in votes)
    passed=(3<=passes<=len(votes)-2 and b['goals_for']>=max(a['goals_for'],always['goals_for'])
            and b['goals_against']<=a['goals_against'] and b['opponents_gained_in_open_play']<=a['opponents_gained_in_open_play']
            and b['teammate_received_before_loss']>a['teammate_received_before_loss'])
    return dict(positions=len(examples),offered=len(votes),passes=passes,totals=by_policy,passed=passed,votes=votes)


def main():
    DEST.mkdir(exist_ok=True)
    frozen_json(DEST/'design.json',dict(prompt=PROMPT,method='After inspecting the public forty, preserve existing '
        'shots and compare a short pass to the actual carry only if the public receiver forecast was onside '
        'with sufficient receiving and lane space. Use actual hosted mean token log probabilities over both '
        'orders. Score two separate previously generated groups. For each require at least three passes and two '
        'carries, more teammate receipts, at least as many goals as usual and always passing, and no extra goals '
        'against or opponent regains. Require strictly more goals in at least one group before a match trial.'))
    reports={}
    for phase in ('fit','validation'):
        reports[phase]=run(phase)
        save(DEST/(phase+'.json'),reports[phase])
        r=reports[phase]
        print(phase,r['passes'],r['offered'],r['totals'],r['passed'],flush=True)
        if not r['passed']:
            break
    passed=(len(reports)==2 and all(r['passed'] for r in reports.values()) and
            any(r['totals']['hosted']['goals_for']>r['totals']['usual']['goals_for'] for r in reports.values()))
    save(DEST/'decision.json',dict(advance=passed,phases=list(reports)))


if __name__=='__main__':
    main()
