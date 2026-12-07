"""Pair the selected defender's reliability fixtures with its immediate predecessor."""
from concurrent.futures import ThreadPoolExecutor
from time import sleep

from compare_clean_defenses import frozen_json
from match_analysis import score_totals
from match_store import save
from play_crowded_warning import read
from qualify_first_defender_at_loss import OUT as CURRENT
from qualify_inkling import file_hash
from study_second_defender import LEDGER
from test_carrier_only_contact import fixture_group
from verify_new_defender_on_unseen_hard_games import OUT as FRESH

OUT = FRESH/'prior-player-on-the-same-forty'


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'results.json').is_file():
        return
    fixtures = read(FRESH/'design.json')
    registration = read(CURRENT/'comparison-player.json')
    previous = LEDGER/registration['reference']
    assert file_hash(previous/'features.json') == registration['reference_sha256']
    assert registration['challenger_sha256'] == fixtures['feature_sha256']
    frozen_json(OUT/'design.json',dict(seeds=fixtures['seeds'],previous=registration['reference_sha256'],
        selected=fixtures['feature_sha256'],method=(
        'Play the immediate predecessor on exactly the forty previously drawn reliability seeds. The '
        'selected player was frozen and had already started these games. This comparison was added '
        'during the reliability test after observing a higher draw rate. Use only for diagnosis; '
        'the original fresh result stands independently. All full-game trajectories must be verified.')))
    with ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(fixture_group,(previous,OUT/f'block-{i}',seeds))
              for i,seeds in enumerate(fixtures['seeds'],1)]
        for job in jobs:
            job.result()
    while not (FRESH/'results.json').exists():
        sleep(10)
    pairs=[]
    for i,seeds in enumerate(fixtures['seeds'],1):
        scores={}
        for arm,root,digest in [('prior',OUT,registration['reference_sha256']),('selected',FRESH,fixtures['feature_sha256'])]:
            folder=root/f'block-{i}'
            assert file_hash(folder/'features.json')==digest
            proof=read(folder/'verified-decisions.json')
            assert sorted(r['seed'] for r in proof if r['verified_decisions']==3001)==seeds
            scores[arm]={r['seed']:r['score'] for r in proof}
        pairs.extend(dict(seed=s,block=i,prior=scores['prior'][s],selected=scores['selected'][s]) for s in seeds)
    def summarize(rs):
        result={k:score_totals([r[k] for r in rs]) for k in ('prior','selected')}
        gain=loss=0
        for r in rs:
            a,b=(r[k][0]>r[k][1]==0 for k in ('prior','selected'))
            gain+=b and not a
            loss+=a and not b
        return dict(**result,gained_clean_win=gain,lost_clean_win=loss)
    save(OUT/'results.json',dict(pairs=pairs,blocks=[summarize([r for r in pairs if r['block']==i]) for i in (1,2)],
         totals=summarize(pairs)))
    print(summarize(pairs),flush=True)


if __name__=='__main__':
    main()
