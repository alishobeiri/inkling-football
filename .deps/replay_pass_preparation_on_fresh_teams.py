"""Test the frozen pre-pass forecast on new hard fixtures if its equal-volume gain transfers."""
from collections import Counter
from functools import partial
from pathlib import Path
from time import sleep
import sys

import numpy as np

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_receiver_forecasts_at_equal_alert_rates import OUT as EQUAL
from learn_receiver_preparation import OUT as FIT, DEFENSE
from match_store import save
from play_crowded_warning import read
from qualify_inkling import file_hash
from receiver_preparation import warning
from replay_mark_before_or_after_release import ARMS, INCUMBENT, engine
from test_counterattack_outlet_context import cached_player

OUT=FIT/'marking-on-fresh-hard-fixtures'


def model():
    design=read(OUT/'design.json')
    path=FIT/'preparation.npz'
    assert file_hash(path)==design['model_sha256']
    with np.load(path,allow_pickle=False) as a:
        params=dict(a)
    return partial(warning,prior=design['prior'],model=params,threshold=design['threshold'])


def main():
    OUT.mkdir(exist_ok=True)
    seeds=read(DEFENSE/'design.json')['confirmation']
    rates=read(EQUAL/'thresholds.json')
    budget=max(map(int,rates))
    frozen_json(OUT/'design.json',dict(seeds=seeds,model_sha256=file_hash(FIT/'preparation.npz'),
        threshold=rates[str(budget)]['preparation'],prior=read(FIT.parent/'model.json')['prior'],
        method='Use the frozen pre-pass threshold which matched the simpler model at its selected warning '
        'volume on the eighty historical tuning games. On the additional forty independently verified '
        'hard fixtures, require at least as many correct dangerous receipts as the simpler model and '
        'at least as high precision, with one strict gain. If it transfers, compare the ordinary policy, '
        'marking before the kick, waiting for confirming flight, and both. Verify every native state over '
        'eight seconds. No new weights or thresholds are selected on these games.'))
    if (OUT/'results.json').is_file():
        return
    while not (EQUAL/'results.json').exists() or 'new_matches' not in read(EQUAL/'results.json'):
        sleep(10)
    comparison=read(EQUAL/'results.json')['new_matches'][str(budget)]
    older,new=comparison['simple'],comparison['preparation']
    target=(new['correct_danger']>=older['correct_danger'] and new['precision']>=older['precision'] and
            (new['correct_danger']>older['correct_danger'] or new['precision']>older['precision']))
    frozen_json(OUT/'forecast-transfer.json',dict(advance=target,comparison=comparison))
    if not target:
        save(OUT/'results.json',dict(advanced=False,reason='The warning gain did not transfer.'))
        return
    records=[]
    cache=cached_player(INCUMBENT/'player')
    try:
        for j,block in enumerate(seeds,1):
            folder=DEFENSE/f'confirmation-{j}'/'current'
            assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==block
            records.extend(collect([folder/f'match-{s}.json' for s in block],'new_matches',cache,OUT,__file__))
    finally:
        cache.db.close()
        for specialist in cache.specialists.values():
            specialist.db.close()
    stats={k:Counter() for k in ARMS}
    for r in records:
        for arm,a in r['arms'].items():
            stats[arm].update(a['outcomes'])
            stats[arm]['offers']+=len(a['offers'])
            stats[arm]['changed_positions']+=any(c['original']!=c['picked'] for c in a['offers'])
    save(OUT/'results.json',dict(advanced=True,positions=len(records),arms=stats))
    print('New hard fixtures',len(records),stats,flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        engine(Path(sys.argv[2]),sys.argv[3],OUT,model())
    else:
        main()
