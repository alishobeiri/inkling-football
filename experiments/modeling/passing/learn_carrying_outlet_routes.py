"""Test whether receiver and passing-lane geometry improves the close-challenge action ranking."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from audit_contested_first_touches import sources
from bootstrap_support_role import wait
from compare_clean_defenses import frozen_json
from learn_escape_after_reception import evaluate, fit_examples, pack
from match_store import save
from play_crowded_warning import read
from probe_carry_after_reception import CHAMPION, OUT as BASE

OUT=BASE/'receiver-and-lane'


def pack_available(path):
    wait(BASE/path.name)
    return pack(path,include_routes=True)


def main():
    OUT.mkdir(exist_ok=True)
    groups=sources()
    train=groups['screen']+groups['new']
    tune=groups['confirmation']
    held={g:sorted(CHAMPION.glob(g+'-*/challenger/match-*.json')) for g in ('screen','confirmation')}
    sets=[{p.name for p in ps} for ps in (train,tune,*held.values())]
    assert list(map(len,sets))==[80,40,40,40] and len(set.union(*sets))==200
    frozen_json(OUT/'design.json',dict(training=[p.name for p in train],tuning=[p.name for p in tune],
        held={g:[p.name for p in paths] for g,paths in held.items()},method=(
        'Use the same three-second physical branches, player-pressure predictors, fitting grid and cutoff '
        'procedure as the first action ranker. For a pass add the possible recipient at the held heading, '
        'upfield progress, interception clearance, receiving room, role and offside risk. For a turn, describe '
        'the outlet it could face. Keep the ordinary button available and exclude new backwards lobs. '
        'On two held cohorts compare the original ranker with the same lob filter and the augmented ranker.')))
    with ProcessPoolExecutor(2) as pool:
        training=[r for batch in pool.map(pack_available,train) for r in batch]
        valid=[r for batch in pool.map(pack_available,tune) for r in batch]
    weights,best,grid=fit_examples(training,valid)
    frozen_json(OUT/'ranking.json',dict(weights=weights.tolist(),cut=best['cut'],l2=best['l2'],outlet_routes=True))
    wait(BASE/'ranking.json')
    previous=read(BASE/'ranking.json')
    prior=np.array(previous['weights'])
    # Zero the added coefficients so the original ranker is scored on exactly the same eligible options.
    prior=np.pad(prior,((0,len(weights)-len(prior)),(0,0)))
    results=dict(training_positions=len(training),tune=best,grid=grid,held={})
    for group,paths in held.items():
        with ProcessPoolExecutor(2) as pool:
            examples=[r for batch in pool.map(pack_available,paths) for r in batch]
        results['held'][group]=dict(pressure_only=evaluate(examples,prior,previous['cut']),
                                   receiver_and_lane=evaluate(examples,weights,best['cut']))
        save(OUT/'results.json',results)
        print(group,results['held'][group],flush=True)


if __name__=='__main__':
    main()
