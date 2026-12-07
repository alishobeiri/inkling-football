"""Compare hosted turnover checkpoints against both the playing policy and its frozen weights."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import sys
from time import sleep

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from match_store import save
from play_crowded_warning import read
from test_defender_running_start import METRICS, value
from train_turnover_action_returns import BUTTONS, EPOCHS, LEDGER, OUT, SYSTEM, records, utility


def improves(candidate, reference):
    return (candidate['goals_against'] <= reference['goals_against']
            and candidate['goals_for'] - candidate['goals_against']
            >= reference['goals_for'] - reference['goals_against']
            and (candidate['goals_against'] < reference['goals_against']
                 or (candidate['stable_regain_by_8s'] > reference['stable_regain_by_8s']
                     and candidate['box_before_regain'] <= reference['box_before_regain'])))


def passes(arms, name):
    candidate = arms[name]
    return (candidate['changed_from_usual'] >= 5 and candidate['changed_from_frozen'] >= 1
            and all(improves(candidate, arms[ref]) for ref in ('usual', 'frozen')))


def sample_choices(group, rows, checkpoints):
    saved = {}
    for name, checkpoint in checkpoints.items():
        dest = OUT/f'{group}-{name}-choices.json'
        if not dest.exists():
            cache = DecisionCache(CACHE, SYSTEM, checkpoint)
            try:
                with ThreadPoolExecutor(4) as pool:
                    buttons = list(pool.map(lambda r: cache.choose(r['text']), rows))
                frozen_json(dest, [dict(seed=r['seed'], tick=r['tick'], button=button)
                                   for r,button in zip(rows,buttons,strict=True)])
            finally:
                cache.db.close()
        saved[name] = {(e['seed'],e['tick']): e['button'] for e in read(dest)}
        assert set(saved[name]) == {(r['seed'],r['tick']) for r in rows}
    return saved


def sample_locked_choices():
    from match_store import load_match
    from measure_first_defender_action_values import FRESH, openings
    chosen = read(OUT/'chosen.json')['epoch']
    if chosen is None:
        return
    rows = []
    for i,block in enumerate(read(BUTTONS/'design.json')['fresh'],1):
        folder = FRESH/f'block-{i}'
        assert sorted(v['seed'] for v in read(folder/'verified-decisions.json') if v['verified_decisions']==3001)==block
        for seed in block:
            rows.extend(dict(seed=seed,tick=t,text=plain) for t,_,plain,_,_ in
                        openings(load_match(folder/f'match-{seed}.json')))
    frozen = (LEDGER/'adapter/sampler-checkpoint.txt').read_text().strip()
    sample_choices('fresh',rows,{'frozen':frozen,chosen:read(OUT/f'{chosen}.json')['sampler']})
    print('Locked choices saved for',len(rows),'prospective positions',flush=True)


def sample_group(group, checkpoints):
    rows = records(group)
    saved = sample_choices(group,rows,checkpoints)
    totals = {name: Counter() for name in ['usual', *checkpoints]}
    for row in rows:
        index = (row['seed'],row['tick'])
        assert set(row['available']) == set(row['outcomes'])
        buttons = {'usual':row['usual'], **{name: choices[index] for name,choices in saved.items()}}
        for name, key in buttons.items():
            outcome = row['outcomes'][key]
            totals[name].update({m:int(outcome[m]) for m in METRICS})
            totals[name].update(changed_from_usual=int(key != row['usual']),
                                changed_from_frozen=int(key != buttons['frozen']), reward=utility(outcome))
    for stats in totals.values():
        stats['reward'] = round(stats['reward'], 4)
    return dict(positions=len(rows), fixtures_with_menu=len({r['seed'] for r in rows}), arms=totals)


def main():
    from dotenv import load_dotenv
    from qualify_inkling import ROOT
    load_dotenv(ROOT/'.env')
    OUT.mkdir(exist_ok=True)
    if (OUT/'decision.json').is_file():
        return
    frozen_json(OUT/'evaluation-design.json', dict(
        select='Require five changes from usual and one from the frozen model on identical wording. '
               'Against each reference require no extra goals against, no worse goal difference, '
               'and either fewer goals against or more stable regains with no more box entries. '
               'Rank eligible epochs by goals against, goal difference, regains and box entries, '
               'breaking ties in favor of the earlier epoch. Lock that epoch before the last forty. '
               'If neither epoch qualifies, stop before the last forty and do not enter full matches.'))
    frozen = (LEDGER/'adapter/sampler-checkpoint.txt').read_text().strip()
    epochs = [f'epoch-{j}' for j in range(1,EPOCHS+1)]
    chosen = None
    results = {}
    for group in ('confirmation','fresh'):
        while (not (OUT/f'{epochs[-1]}.json').is_file() or
               not (BUTTONS/'returns.json').is_file() or group not in read(BUTTONS/'returns.json')):
            sleep(8)
        tested = epochs if group=='confirmation' else [chosen]
        checkpoints = {'frozen':frozen, **{e:read(OUT/f'{e}.json')['sampler'] for e in tested}}
        result = sample_group(group,checkpoints)
        arms = result['arms']
        if group=='confirmation':
            eligible = [e for e in epochs if passes(arms,e)]
            chosen = max(eligible,key=lambda e:value(arms[e])) if eligible else None
            frozen_json(OUT/'chosen.json',dict(epoch=chosen))
        passed = chosen is not None and passes(arms,chosen)
        results[group] = dict(**result, chosen=chosen, passed=passed)
        save(OUT/'results.json',results)
        for name,stats in arms.items():
            print(group,name,result['positions'],dict(stats),flush=True)
        if not passed:
            break
    frozen_json(OUT/'decision.json',dict(epoch=chosen,
        advance=len(results)==2 and all(v['passed'] for v in results.values())))


if __name__=='__main__':
    if sys.argv[1:]==['--sample-locked']:
        sample_locked_choices()
    else:
        main()
