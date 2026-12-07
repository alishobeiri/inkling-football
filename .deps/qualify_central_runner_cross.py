"""Evaluate Inkling's validated crossing prompt from kickoff on new hard fixtures."""
import shutil

from central_runner_cross import SYSTEM, briefing, reconsider
from compare_clean_defenses import frozen_json
from match_store import load_match
from measure_first_defender_action_values import MATCHES, FRESH
from play_crowded_warning import read
from player_context import messages_at
from qualify_coached_delivery import run_paired_study
from qualify_early_midfield_cover import OUT as MIDFIELD
from qualify_hard_demonstration_read import fresh_blocks
from qualify_inkling import file_hash
from study_second_defender import LEDGER
from test_central_runner_from_the_wing import OUT as REPLAYS, cases

OUT=REPLAYS/'full-hard-matches'
CONFIG=dict(system=SYSTEM,interval=4,cooldown=80)


def check_cards():
    counts={}
    for group,blocks in read(REPLAYS/'design.json')['groups'].items():
        count=0
        for index,seeds in enumerate(blocks,1):
            d=FRESH/f'block-{index}' if group=='fresh' else MATCHES/f'{group}-{index}'/'challenger'
            for seed in seeds:
                record=read(REPLAYS/group/f'seed-{seed}.json')['records']
                if not record:
                    continue
                game=load_match(d/f'match-{seed}.json')
                game['features']['central_runner_cross']=CONFIG
                sampled=cases(game)
                assert [v[0] for v in sampled]==[r['tick'] for r in record]
                for (t,_,simple,detail,tag),r in zip(sampled,record,strict=True):
                    original=game['decisions'][t]['reply']
                    a,b,new=briefing(game,t,original)
                    assert (a,b)==(simple,detail) and new['options']==tag['options']
                    prompts=[]
                    def choose(prompt):
                        prompts.append(prompt)
                        return r['choices']['valued']
                    assert reconsider(game,t,original,choose)==r['choices']['valued']
                    assert prompts==[messages_at(game,t)] and prompts[0][1]['content']==detail
                    count+=1
        assert count==read(REPLAYS/'results.json')[group]['positions']
        counts[group]=count
    frozen_json(OUT/'verified-replay-menus.json',counts)


def main():
    if (OUT/'decision.json').exists():
        return
    assert read(REPLAYS/'decision.json')==dict(menu='valued',advance=True)
    OUT.mkdir(exist_ok=True)
    if not (OUT/'design.json').exists():
        blocks=fresh_blocks('an onside central receiver from an inward-facing wing on hard',
                            [d/'design.json' for d in (MATCHES,MIDFIELD)])
        frozen_json(OUT/'design.json',dict(**blocks,method=(
            'On a clean sheet, start the validated crossing menu from kickoff every four ticks when '
            'eligible. Preserve eight seconds of ordinary reacting play after each offer. Have the '
            'same hosted Inkling choose from the usual action and viable onside deliveries. Play '
            'the same previously unplayed seeds with the selected player. Require no fewer wins '
            'or clean wins, no additional goals against and no worse goal difference with strictly '
            'more clean wins or fewer concessions, in each of two sets of forty.')))
    if not (OUT/'verified-replay-menus.json').exists():
        check_cards()
    selection=read(LEDGER/'selection.json')
    ref=LEDGER/selection['player']
    series=read(LEDGER/selection['verified_recent_fixture_series'])
    assert file_hash(ref/'features.json')==series['feature_sha256']
    dest=OUT/'player'
    dest.mkdir(exist_ok=True)
    features=read(ref/'features.json')
    assert 'central_runner_cross' not in features
    frozen_json(dest/'features.json',dict(features,central_runner_cross=CONFIG))
    for name in ('tactics.txt','sampler-checkpoint.txt'):
        if not (dest/name).exists():
            shutil.copyfile(ref/name,dest/name)
        assert file_hash(dest/name)==file_hash(ref/name)
    frozen_json(OUT/'comparison-player.json',dict(reference=selection['player'],
        reference_sha256=series['feature_sha256'],challenger_sha256=file_hash(dest/'features.json')))
    run_paired_study(OUT,read(OUT/'design.json'),dest,ref,series,'central_runner_cross',
        'onside_cross_from_the_wing','Show the onside central receiver, space and ground lane from the wing')


if __name__=='__main__':
    main()
