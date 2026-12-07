"""Compare a compact defender observation from kickoff against the same forty hard fixtures."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import shutil

from audit_defensive_demonstrations import OUT as AUDIT, MATCHES, FRESH
from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import qualifies
from defensive_demonstration_context import reconsider, eligible, SCOUT
from match_analysis import score_totals
from match_store import load_match
from play_crowded_warning import read
from player_context import ACTION_KEYS, messages_at
from qualify_inkling import file_hash
from test_carrier_only_contact import fixture_group

OUT = AUDIT/'compact-field-from-kickoff'
FEATURE = 'defensive_demonstration_context'


def prepare():
    OUT.mkdir(exist_ok=True)
    base = MATCHES/'player'
    player = OUT/'player'
    player.mkdir(exist_ok=True)
    design = read(FRESH/'design.json')
    assert file_hash(base/'features.json') == design['feature_sha256']
    features = read(base/'features.json')
    assert FEATURE not in features
    features[FEATURE] = dict(interval=8)
    frozen_json(player/'features.json', features)
    for name in ('sampler-checkpoint.txt','tactics.txt'):
        if not (player/name).exists():
            shutil.copyfile(base/name,player/name)
        assert file_hash(player/name) == file_hash(base/name)
    frozen_json(OUT/'design.json', dict(seeds=design['seeds'],reference_features=design['feature_sha256'],
        candidate_features=file_hash(player/'features.json'),scope='Exploratory comparison on previously observed hard fixtures. Same hosted checkpoint and two original suggestions. Add a categorical view every eight ticks during eligible carries while the clean sheet is intact. All native action keys remain available.',
        criterion='In each group of twenty, require as many wins and clean wins, no worse goal difference and no more concessions, with a strict improvement in clean wins or concessions. Use fresh fixtures for subsequent qualification.'))
    return player,design['seeds']


def verify_observation(path):
    game = load_match(path)
    game['features'][FEATURE] = dict(interval=8)
    count = 0
    for tick,row in enumerate(game['decisions']):
        original = row['reply']
        source = messages_at(game,tick) if tick%8 == 0 and eligible(row['state']) else None
        matched = SCOUT.fullmatch(source[1]['content']) if source and source[0]['content'] == game['system_prompt'] else None
        expected = bool(matched and original in matched.groups()[1:])
        requests = []
        def choose(request):
            requests.append(request)
            return original
        assert reconsider(game,tick,original,choose) == original
        assert bool(requests) == expected
        if expected:
            assert requests == [messages_at(game,tick)]
            assert requests[0][0] == source[0] and requests[0][1]['content'].endswith(source[1]['content'])
            assert row[FEATURE]['options'] == list(ACTION_KEYS)
            count += 1
    return count


def compare(group,seeds):
    name = f'block-{group}'
    old,new = FRESH/name,OUT/name
    scores = {'incumbent':[], 'compact':[]}
    totals = Counter()
    for folder in (old,new):
        assert sorted(x['seed'] for x in read(folder/'verified-decisions.json') if x['verified_decisions']==3001) == seeds
    for seed in seeds:
        a,b = (load_match(folder/f'match-{seed}.json') for folder in (old,new))
        scores['incumbent'].append(a['score'])
        scores['compact'].append(b['score'])
        for row in b['decisions']:
            if tag := row.get(FEATURE):
                totals.update(offers=1,changed_buttons=int(tag['original']!=row['reply']),
                              outside_suggestions=int(row['reply'] not in tag['suggested']))
        for left,right in zip(a['decisions'],b['decisions'],strict=True):
            assert left['state'] == right['state']
            if left['reply'] != right['reply']:
                assert right[FEATURE]['original'] == left['reply']
                totals['divergent_games'] += 1
                break
    stats = {side:score_totals(values) for side,values in scores.items()}
    report = dict(seeds=seeds,scores=scores,totals=stats,usage=totals,
                  passed=bool(totals['divergent_games'] and qualifies(stats['incumbent'],stats['compact'])))
    frozen_json(OUT/(name+'.json'),report)
    return report


def main():
    player,blocks = prepare()
    for group,seeds in enumerate(blocks,1):
        for seed in seeds[:2]:
            count = verify_observation(FRESH/f'block-{group}'/f'match-{seed}.json')
            print('Archived observation round-trip',seed,count,flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(fixture_group,(player,OUT/f'block-{group}',seeds))
                for group,seeds in enumerate(blocks,1)]
        reports = []
        for group,(job,seeds) in enumerate(zip(jobs,blocks,strict=True),1):
            job.result()
            reports.append(compare(group,seeds))
    pooled = {side:score_totals([score for g in reports for score in g['scores'][side]]) for side in reports[0]['scores']}
    report = dict(totals=pooled,advance=all(g['passed'] for g in reports),block_passed=[g['passed'] for g in reports])
    frozen_json(OUT/'decision.json',report)
    print(report,flush=True)


if __name__ == '__main__':
    main()
