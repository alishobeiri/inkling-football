"""Add independent training fixtures and reserve a previously unfit forty for a final policy check."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from compare_clean_defenses import frozen_json
from finish_regain_pass_or_carry import OUT, gather
from play_counterattack_assignment import INITIAL
from play_crowded_warning import read
from qualify_inkling import file_hash
from test_counterattack_outlet_context import groups


def sources():
    stages=dict(groups())
    stages['reserved']=[INITIAL/f'screen-{j}/current' for j in (1,2)]
    return {k:[p for d in dirs for p in sorted(d.glob('match-*.json'))] for k,dirs in stages.items()}


def main():
    design=read(OUT/'design.json'); groups_=sources()
    used={s for ss in design['seeds'].values() for s in ss}
    for ps in groups_.values():
        ss={int(p.stem[6:]) for p in ps}
        assert len(ss)==len(ps)==40 and not used.intersection(ss)
        used.update(ss)
        for d in {p.parent for p in ps}:
            assert file_hash(d/'features.json')==design['feature_sha256']
            certified=read(d/'verified-decisions.json')
            assert sorted(r['seed'] for r in certified if r['verified_decisions']==3001)==sorted(int(p.stem[6:]) for p in ps if p.parent==d)
    frozen_json(OUT/'expanded-design.json',dict(groups={k:[int(p.stem[6:]) for p in v] for k,v in groups_.items()},
        method='Use the two additional groups replayed and separate only for expanding training from 40 to 120 fixture-level paired returns. Fit the original 40 independently as designed. The reserved forty has never contributed action outcomes to either fit. Before examining the held paired outcomes choose a final policy between a plain menu and a regularized full-match advantage prompt using only the 120 training fixtures. Evaluate on the two disjoint held forties and on the reserved forty. Every match contains at most one intervention. Register promotion only with independent new full fixtures.'))
    with ThreadPoolExecutor(3) as pool:list(pool.map(gather,groups_.items()))


if __name__=='__main__':
    main()
