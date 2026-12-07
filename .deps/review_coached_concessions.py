"""Review everything that broke a clean sheet in either arm of the verified cross-defense trial."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from match_store import save
from play_crowded_warning import read
from qualify_coached_delivery import OUT
from trace_clean_sheet_origins import analyze, summarize
from trace_deep_turnover_actions import one as native_turnover


def main():
    report = {}
    for arm in ('current', 'challenger'):
        paths = sorted(OUT.glob('*-*/' + arm + '/match-*.json'))
        assert len(paths) == 80 and len({p.name for p in paths}) == 80
        with ProcessPoolExecutor(2) as pool:
            events = [e for batch in pool.map(analyze, paths) for e in batch]
        totals = read(OUT / 'paired-eighty.json')['coached' if arm == 'challenger' else 'usual']
        assert len(events) == totals['goals_against']
        first = [e for e in events if e['first']]
        assert len(first) == 80 - totals['clean_sheets']
        by_seed = {int(p.stem[6:]): p for p in paths}
        deep = [(by_seed[e['seed']], e) for e in first if e['chain'].get('our_x', 0) < 0
                and e['chain']['opponent_xy'] and e['chain']['opponent_xy'][0] < 0]
        with ProcessPoolExecutor(2) as pool:
            physical = list(pool.map(native_turnover, deep))
        report[arm] = dict(goals=events, summary=summarize(events),
            first_when=Counter('leading' if e['score'][0] > e['score'][1] else 'level' for e in first),
            native_own_half_losses=physical, last_touch=Counter(r['last_physical'] for r in physical))
        save(OUT / 'possession-before-conceding.json', report)
        print(arm, len(events), len(first), len(deep), report[arm]['last_touch'], flush=True)


if __name__ == '__main__':
    main()
