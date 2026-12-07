"""Keep separately reserved clean-win checks for each newly promoted full-match policy."""
from time import sleep

from compare_clean_defenses import frozen_json
from match_store import save
from play_crowded_warning import read
from qualify_central_runner_cross import OUT as CROSS
from qualify_hard_demonstration_read import fresh_blocks
from qualify_inkling import file_hash
from qualify_measured_defensive_outcomes import OUT as MEASURED
from qualify_unranked_defender_options import OUT as NEUTRAL
from verify_new_defender_on_unseen_hard_games import verify_blocks

STUDIES=(CROSS,NEUTRAL,MEASURED)


def main():
    reserved=set()
    for p in STUDIES:
        while not (p/'design.json').exists():
            sleep(5)
        plan=read(p/'design.json')
        reserved.update(s for k in ('screen','confirmation') for b in plan[k] for s in b)
    for p in STUDIES:
        out=p/'independent-hard-reliability'
        out.mkdir(exist_ok=True)
        if not (out/'fixtures.json').exists():
            batches=fresh_blocks('independent clean wins after '+str(p.parent.name),
                                 [d/'design.json' for d in STUDIES])
            seeds=batches['screen']
            assert not reserved.intersection(s for b in seeds for s in b)
            frozen_json(out/'fixtures.json',dict(seeds=seeds,method=(
                'If this policy qualifies on the paired full games, measure its clean wins on these '
                'two further groups of twenty Hard seeds. This check does not select the policy. '
                'Require twenty wins without conceding in both groups. Independently verify every state and choice.')))
        seeds=read(out/'fixtures.json')['seeds']
        flat={s for b in seeds for s in b}
        assert len(flat)==40 and len(seeds)==2 and all(len(b)==20 for b in seeds) and not flat.intersection(reserved)
        reserved.update(flat)
    for p in STUDIES:
        out=p/'independent-hard-reliability'
        if (out/'results.json').exists():
            continue
        while not (p/'decision.json').exists():
            sleep(10)
        if not read(p/'decision.json')['qualified']:
            save(out/'results.json',dict(played=False,reason='The candidate did not qualify in both full-match tests.'))
            continue
        profile=p/'player'
        cfg=dict(read(out/'fixtures.json'),feature_sha256=file_hash(profile/'features.json'))
        frozen_json(out/'design.json',cfg)
        verify_blocks(profile,out,cfg)


if __name__=='__main__':
    main()
