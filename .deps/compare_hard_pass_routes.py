"""Compare actual outcomes when the same two buttons are presented with a pass destination."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from bootstrap_support_role import wait
from branch_return_run import collect
from collect_hard_context_examples import OUT as STUDY, folders
from compare_clean_defenses import frozen_json
from match_store import save
from replay_hard_game_choices import OUT
import replay_hard_game_choices
from test_counterattack_outlet_context import cached_player


def main():
    paths = folders()['test']
    frozen_json(OUT / 'pass-design.json', dict(
        fixtures=[int(p.stem[6:]) for p in paths], seconds=8,
        method='Pair both wordings from every held open-play position where a pass option has a calculable destination. Never select a position using which button Inkling chose. Give each wording once, resume the identical underlying policy, and verify every native state. An outcome can be attributed to the first choice only within that short window.'))
    wait(STUDY / 'destination-held-choices.json')
    def evaluate(group):
        cache = cached_player(paths[0].parent)
        try:
            return collect(paths, group, cache, OUT, replay_hard_game_choices.__file__)
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
    with ThreadPoolExecutor(2) as pool:
        basic, routes = list(pool.map(evaluate, ('basic-pass', 'destination-pass')))
    assert [(r['seed'], r['tick']) for r in basic] == [(r['seed'], r['tick']) for r in routes]
    changed = 0
    totals = {'basic': Counter(), 'destinations': Counter(), 'usual': Counter()}
    for a, b in zip(basic, routes, strict=True):
        assert a['baseline'] == b['baseline'] and a['usual'] == b['usual']
        if a['selected'] == b['selected']:
            assert a['endpoint'] == b['endpoint'] and a['buttons'] == b['buttons']
        else:
            changed += 1
        for dst, data in [('usual', a['baseline']), ('basic', a['candidate']), ('destinations', b['candidate'])]:
            totals[dst].update(data)
    result = dict(positions=len(basic), changes=changed, totals=totals)
    save(OUT / 'pass-destinations.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
