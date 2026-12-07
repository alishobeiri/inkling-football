"""Play the two-order defender prompt from kickoff once its independent replays qualify."""
import shutil
from time import sleep

from compare_clean_defenses import frozen_json
from match_store import load_match, save
from measure_first_defender_action_values import MATCHES, FRESH
from play_crowded_warning import read
from player_context import messages_at
from qualify_central_runner_cross import OUT as CROSSING
from qualify_coached_delivery import run_paired_study
from qualify_hard_demonstration_read import fresh_blocks
from qualify_inkling import file_hash
from study_second_defender import LEDGER
from test_unranked_defender_options import OUT as REPLAYS, case
from unranked_defender_options import menu, reconsider, SYSTEM

OUT=REPLAYS/'full-hard-matches'
CONFIG=dict(system=SYSTEM,interval=8,cooldown=80)


def check_cards(groups):
    counts={}
    for group,blocks in groups.items():
        count=0
        for index,seeds in enumerate(blocks,1):
            folder=FRESH/f'block-{index}' if group=='fresh' else MATCHES/f'{group}-{index}'/'challenger'
            for seed in seeds:
                records=read(REPLAYS/group/f'seed-{seed}.json')['records']
                if not records:
                    continue
                g=load_match(folder/f'match-{seed}.json')
                g['features']['unranked_defender_options']=CONFIG
                for r in records:
                    tick=r['tick']
                    original=g['decisions'][tick]['reply']
                    _,_,a,b,_=case(g,tick)
                    briefs,tag=menu(g,tick,original)
                    assert briefs==[a,b] and tag['original']==original
                    votes=[r['choices']['basic'],r['choices']['valued']]
                    picked=votes[0] if votes[0]==votes[1] else original
                    source=messages_at(g,tick)
                    requests=[]
                    def choose(prompt):
                        requests.append(prompt)
                        return votes[len(requests)-1]
                    assert reconsider(g,tick,original,choose)==picked
                    assert [m[1]['content'] for m in requests]==briefs
                    assert all(m[0]['content']==SYSTEM for m in requests)
                    assert messages_at(g,tick)==(requests[0] if votes[0]==votes[1] else source)
                    count+=1
        assert count==read(REPLAYS/'results.json')[group]['positions']
        counts[group]=count
    frozen_json(OUT/'verified-replay-menus.json',counts)


def main():
    if (OUT/'decision.json').is_file():
        return
    OUT.mkdir(exist_ok=True)
    if not (OUT/'design.json').is_file():
        blocks=fresh_blocks('two-order defense on the next hard opponent',
                            [p/'design.json' for p in (MATCHES,CROSSING)])
        frozen_json(OUT/'design.json',dict(**blocks,method=(
            'After three independent paired replay sets, play from kickoff against the player '
            'selected after the wing-delivery test. On an eligible defensive tick give both '
            'options in both orders, without indicating the demonstration favorite. Take the '
            'unanimous Inkling answer or the usual Inkling answer if the answers differ. Keep '
            'eight seconds between interventions. Apply paired win, clean-win, concession and '
            'goal-difference gates separately on two sets of forty fresh complete Hard fixtures.')))
    while not (REPLAYS/'decision.json').is_file():
        sleep(10)
    if not read(REPLAYS/'decision.json')['advance']:
        save(OUT/'decision.json',dict(qualified=False,full_matches_played=False,
             reason='Two-order defensive choices did not reproduce the replay improvement on all three sets.'))
        return
    if not (OUT/'verified-replay-menus.json').exists():
        check_cards(read(REPLAYS/'design.json')['groups'])
    while not (CROSSING/'decision.json').is_file():
        sleep(10)
    selection=read(LEDGER/'selection.json')
    ref=LEDGER/selection['player']
    series=read(LEDGER/selection['verified_recent_fixture_series'])
    assert file_hash(ref/'features.json')==series['feature_sha256']
    dest=OUT/'player'
    dest.mkdir(exist_ok=True)
    features=read(ref/'features.json')
    assert 'unranked_defender_options' not in features
    frozen_json(dest/'features.json',dict(features,unranked_defender_options=CONFIG))
    for name in ('sampler-checkpoint.txt','tactics.txt'):
        if not (dest/name).exists():
            shutil.copyfile(ref/name,dest/name)
        assert file_hash(dest/name)==file_hash(ref/name)
    frozen_json(OUT/'comparison-player.json',dict(reference=selection['player'],reference_sha256=series['feature_sha256'],
                challenger_sha256=file_hash(dest/'features.json')))
    run_paired_study(OUT,read(OUT/'design.json'),dest,ref,series,'unranked_defender_options',
        'unranked_defense','Choose the defensive move from the field with both button orders')


if __name__=='__main__':
    main()
