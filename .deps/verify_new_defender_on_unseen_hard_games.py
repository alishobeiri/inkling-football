"""Check a newly selected player's clean-win reliability on forty previously unused hard fixtures."""
from concurrent.futures import ThreadPoolExecutor
from time import sleep

from compare_clean_defenses import frozen_json
from match_analysis import score_totals
from match_store import save
from play_crowded_warning import read
from qualify_first_defender_at_loss import OUT as PARENT
from qualify_hard_demonstration_read import fresh_blocks, OUT as OLD
from qualify_inkling import file_hash
from qualify_own_half_outlet_evidence import OUT as PASS
from qualify_settled_outlet_risk import OUT as OUTLET
from qualify_central_carry_cover import OUT as CARRY
from test_carrier_only_contact import fixture_group

OUT=PARENT/'independent-hard-reliability'


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'results.json').exists():
        return
    if not (OUT/'design.json').exists():
        new=fresh_blocks('untouched hard clean-win test for the newly selected first-defender context',
                         [p/'design.json' for p in (PARENT,OLD,PASS,OUTLET,CARRY)])
        frozen_json(OUT/'design.json',dict(seeds=new['screen'],feature_sha256=file_hash(PARENT/'player/features.json'),
            method='If selected in both paired match comparisons, run the identical hosted player from kickoff '
            'on forty previously unused hard fixtures, frozen as two ordered blocks of twenty. Require twenty '
            'wins with zero goals conceded in each block to demonstrate clean-win reliability. Verify all '
            '3,001 simulator states and hosted choices. These fixtures do not select the prompt or alter the player.'))
    while not (PARENT/'decision.json').exists():
        sleep(10)
    if not read(PARENT/'decision.json')['qualified']:
        save(OUT/'results.json',dict(played=False,reason='The new player did not qualify.'))
        return
    verify_blocks(PARENT/'player',OUT,read(OUT/'design.json'))


def verify_blocks(profile,output,plan):
    assert file_hash(profile/'features.json')==plan['feature_sha256']
    with ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(fixture_group,(profile,output/f'block-{i}',block)) for i,block in enumerate(plan['seeds'],1)]
        for job in jobs:
            job.result()
    groups=[];all_scores=[]
    for i,seeds in enumerate(plan['seeds'],1):
        folder=output/f'block-{i}'
        proof=read(folder/'verified-decisions.json')
        assert sorted(r['seed'] for r in proof if r['verified_decisions']==3001)==seeds
        assert file_hash(folder/'features.json')==plan['feature_sha256']
        scores=read(folder/'summary.json')['scores']
        assert len(scores)==len(seeds)==20
        groups.append(score_totals(scores))
        all_scores.extend(scores)
    save(output/'results.json',dict(played=True,blocks=groups,totals=score_totals(all_scores),
         both_twenty_unbeaten_and_clean=all(g['clean_wins']==20 for g in groups)))
    print(read(output/'results.json'),flush=True)


if __name__=='__main__':
    main()
