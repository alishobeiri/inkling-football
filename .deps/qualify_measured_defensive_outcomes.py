"""Measure the independently replay-tested defensive outcome counts in fresh full Hard games."""
import shutil
from time import sleep

from compare_clean_defenses import frozen_json
from match_store import load_match
from measure_first_defender_action_values import MATCHES,FRESH
from play_crowded_warning import read
from player_context import messages_at
from qualify_central_runner_cross import OUT as CROSS
from qualify_coached_delivery import run_paired_study
from qualify_hard_demonstration_read import fresh_blocks
from qualify_inkling import file_hash
from qualify_unranked_defender_options import CONFIG, OUT as NEUTRAL
from show_paired_outcomes_for_defensive_buttons import OUT as REPLAY, calibrated
from study_second_defender import LEDGER
from test_unranked_defender_options import case
from unranked_defender_options import reconsider

OUT=REPLAY/'full-hard-matches'


def check_cards(groups,cfg):
    counts={}
    for group in ('confirmation','fresh'):
        verified=0
        for index,block in enumerate(groups[group],1):
            folder=FRESH/f'block-{index}' if group=='fresh' else MATCHES/f'{group}-{index}'/'challenger'
            for seed in block:
                rows=read(REPLAY/group/f'seed-{seed}.json')
                if not rows:
                    continue
                g=load_match(folder/f'match-{seed}.json')
                g['features']['unranked_defender_options']=cfg
                for r in rows:
                    tick=r['tick']
                    _,_,one,two,tag=case(g,tick)
                    expected=[calibrated(text,tag,cfg['outcome_counts']) for text in (one,two)]
                    source=messages_at(g,tick)
                    votes=r['votes']
                    requests=[]
                    def choose(prompt):
                        requests.append(prompt)
                        return votes[len(requests)-1]
                    key=reconsider(g,tick,tag['original'],choose)
                    assert key==r['picks']['calibrated']
                    assert [p[1]['content'] for p in requests]==expected
                    assert messages_at(g,tick)==(requests[0] if votes[0]==votes[1] else source)
                    verified+=1
        assert verified==read(REPLAY/'results.json')[group]['positions']
        counts[group]=verified
    frozen_json(OUT/'verified-replay-menus.json',counts)


def main():
    if (OUT/'decision.json').is_file():
        return
    assert read(REPLAY/'decision.json')['advance']
    cfg=dict(CONFIG,outcome_counts=read(REPLAY/'development-counts.json'))
    OUT.mkdir(exist_ok=True)
    if not (OUT/'design.json').is_file():
        groups=fresh_blocks('measured goals after either defensive movement on hard',
                            [p/'design.json' for p in (MATCHES,CROSS,NEUTRAL)])
        frozen_json(OUT/'design.json',dict(**groups,method=(
            'Preserve both candidate buttons, their forecasts, both orders and the ordinary fallback. '
            'Show outcomes from the 78 development comparisons used in the held replay test. Compare '
            'with the player selected after the unranked defender test, on two independent forties '
            'from kickoff. Require the same wins, clean-win, concession and goal-difference gates.')))
    if not (OUT/'verified-replay-menus.json').exists():
        check_cards(read(REPLAY/'design.json')['groups'],cfg)
    while not (NEUTRAL/'decision.json').exists():
        sleep(10)
    selection=read(LEDGER/'selection.json')
    ref=LEDGER/selection['player']
    series=read(LEDGER/selection['verified_recent_fixture_series'])
    assert file_hash(ref/'features.json')==series['feature_sha256']
    dest=OUT/'player'
    dest.mkdir(exist_ok=True)
    features=read(ref/'features.json')
    assert features.get('unranked_defender_options',CONFIG)==CONFIG
    frozen_json(dest/'features.json',dict(features,unranked_defender_options=cfg))
    for name in ('sampler-checkpoint.txt','tactics.txt'):
        if not (dest/name).exists():
            shutil.copyfile(ref/name,dest/name)
        assert file_hash(dest/name)==file_hash(ref/name)
    frozen_json(OUT/'comparison-player.json',dict(reference=selection['player'],
                reference_sha256=series['feature_sha256'],challenger_sha256=file_hash(dest/'features.json')))
    run_paired_study(OUT,read(OUT/'design.json'),dest,ref,series,'unranked_defender_options',
                     'measured_defensive_outcomes','Compare measured defensive outcomes for the two available moves')


if __name__=='__main__':
    main()
