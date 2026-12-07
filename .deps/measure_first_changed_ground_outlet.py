"""Measure the first different pass in each independently verified full-match pair."""
from concurrent.futures import ProcessPoolExecutor

from match_store import after, load_match, save
from play_crowded_warning import read
from play_secure_regain_matches import OUT


def following(game, tick):
    before = game['decisions'][tick]['state']
    steps_left = len(game['decisions']) - tick
    loss = outlet = advanced = False
    for j in range(tick, tick + min(50, steps_left)):
        s = after(game, j)
        side, shirt = s['possession']
        if s['mode'] != 'normal' or s['score'] != before['score']:
            break
        if side == 1:
            loss = s['ball'][0] < 0
            break
        if side == 0:
            outlet |= shirt != before['active']
            advanced |= (s['ball'][0] - before['ball'][0]) * 54.4 >= 8
    score = after(game, tick + min(150, steps_left) - 1)['score']
    return dict(outlet=outlet, own_half_loss=loss, safe_outlet=outlet and not loss,
                advanced=advanced, gf=score[0]-before['score'][0], ga=score[1]-before['score'][1])


def one(path):
    ordinary = load_match(path.parent.parent/'current'/path.name)
    candidate = load_match(path)
    for t, (a, b) in enumerate(zip(ordinary['decisions'], candidate['decisions'], strict=True)):
        assert a['state'] == b['state']
        if a['reply'] != b['reply']:
            tag = b['secure_regain_pass']
            assert a['reply'] == tag['original'] and b['reply'] == tag['alternative']
            return dict(seed=ordinary['seed'], tick=t, steps_left=len(ordinary['decisions'])-t,
                        score=a['state']['score'], current=following(ordinary,t), outlet=following(candidate,t))
    assert ordinary['score'] == candidate['score']
    return dict(seed=ordinary['seed'], tick=None)


def main():
    report = {}
    for stage in ('screen', 'confirmation'):
        if not (OUT/(stage+'.json')).exists():
            continue
        paths = sorted(OUT.glob(stage+'-*/outlet/match-*.json'))
        assert len(paths) == len({p.name for p in paths}) == 40
        for directory in {d for p in paths for d in (p.parent,p.parent.parent/'current')}:
            assert sum(r['verified_decisions']==3001 for r in read(directory/'verified-decisions.json'))==20
        with ProcessPoolExecutor(2) as pool:
            cases = list(pool.map(one, paths))
        changed = [r for r in cases if r['tick'] is not None]
        five = [r for r in changed if r['steps_left'] >= 50]
        fifteen = [r for r in changed if r['steps_left'] >= 150]
        totals = {}
        for arm in ('current','outlet'):
            totals[arm] = {k: sum(r[arm][k] for r in five)
                           for k in ('outlet','safe_outlet','own_half_loss','advanced')}
            totals[arm].update(gf=sum(r[arm]['gf'] for r in fifteen), ga=sum(r[arm]['ga'] for r in fifteen))
        report[stage]=dict(fixtures=40, first_changed=len(changed), five_second_windows=len(five),
                           fifteen_second_windows=len(fifteen), totals=totals, cases=cases)
        print(stage, len(changed), len(five), len(fifteen), totals, flush=True)
    assert report and (OUT/'decision.json').is_file()
    save(OUT/'first-changed-pass.json', report)


if __name__ == '__main__':
    main()
