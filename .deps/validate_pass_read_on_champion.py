"""Validate pre-kick receiver and five-second risk estimates on the newly promoted player."""
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match, save
from measure_delivery_alternatives import FUNCTIONS, OUT as FIT
from measure_first_touch_kick_window import observe
from offside_attempt import initial_request
from pass_delivery_value import BUTTONS, estimates, routes
from pass_recipient_forecast import recipients
from passing_targets import held_key
from play_crowded_warning import read
from qualify_coached_delivery import OUT as CHAMPION
from short_pass_projection import UNIT

OUT = CHAMPION / 'checking-the-pass-forecast'


def native_contacts(log):
    target = {}
    touches = []
    for line in log.read_text().splitlines():
        fields = line.split()
        if fields[0] == 'P':
            _, ms, side, shirt = map(int, fields[1:5])
            target[ms, side, shirt] = int(fields[8])
        elif fields[0] == 'T':
            tick, ms, side, shirt, action, kind = map(int, fields[1:])
            touches.append((tick, ms, side, shirt, action, kind))
    return [(*e, target.get((e[1], e[2], e[3]))) for e in touches]


def label(path):
    dest = OUT / path.name
    if dest.exists():
        return read(dest)
    game = load_match(path)
    rows = game['decisions']
    outcome_model = read(FIT / 'model.json')
    recipient_model = read(FIT / 'receiver-at-contact/model.json')
    api = observe()
    from football_loop import state
    with simulator_slot(), TemporaryDirectory() as tmp:
        env, _, ids = setup(game, path)
        log = Path(tmp) / 'contacts'
        try:
            api.football_audit_reset_pose()
            raw = env.reset()[0]
            assert api.football_audit_open(bytes(log)) == 0
            for tick, row in enumerate(rows):
                api.football_audit_step(tick)
                raw = env.step(ids[row['action']])[0][0]
            assert state(raw, 12, game['features']) == game['final_state']
        finally:
            api.football_audit_open(None)
            api.football_audit_reset_pose()
            env.close()
        touches = native_contacts(log)
    times = [e[0] for e in touches]
    events = []
    for t, r in enumerate(rows[:-50]):
        s = r['state']
        k = r['reply']
        if k not in BUTTONS or s['ball'][0] >= 0 or held_key(s) not in UNIT or not initial_request(rows, t):
            continue
        geom = routes(s).get(k)
        if not geom:
            continue
        upto = next((i for i in range(t+1, t+51) if rows[i]['state']['mode'] != 'normal'
                     or rows[i]['state']['score'] != s['score']), t+51)
        events_here = touches[bisect_left(times,t):bisect_left(times,upto-1)]
        first_other = next((e for e in events_here if e[2] != 0 or e[3] != s['active']), None)
        kick = next((e for e in events_here if e[2:6] == (0,s['active'],FUNCTIONS[k],0)
                     and e[0]-t<15 and (first_other is None or e[1]<first_other[1])), None)
        other = first_other if kick else None
        ours_advanced = False
        lost_own_half = False
        for i in range(t+1, upto):
            after = rows[i]['state']
            if after['possession'][0] == 1:
                lost_own_half = after['ball'][0] < 0
                break
            if after['possession'][0] == 0 and (after['ball'][0]-s['ball'][0])*54.4 >= 8:
                ours_advanced = True
        dests = {}
        for name in ('target', 'teammate'):
            order = recipients(s, k, recipient_model[name]['heads'][BUTTONS.index(k)])
            dests[name] = dict(top=[n for _,n in order[:2]], confidence=round(order[0][0], 5))
        events.append(dict(seed=game['seed'], tick=t, button=k, geometric=geom['shirt'],
            target=kick[-1] if kick else None, teammate=other[3] if other and other[2]==0 else None,
            predictions=dests, risks=estimates(geom, outcome_model['heads'][k]),
            outcomes=dict(touch=bool(other and other[2]==0), loss=lost_own_half, advanced=ours_advanced)))
    save(dest, events)
    return events


def summarize(events):
    fit = read(FIT / 'model.json')
    report = {}
    for k in ('all', *BUTTONS):
        subset = events if k=='all' else [e for e in events if e['button']==k]
        if not subset:
            continue
        scores = {}
        for name in ('target', 'teammate'):
            cases = [e for e in subset if e[name] is not None and e[name]>=0]
            if cases:
                scores[name] = dict(cases=len(cases), geometry=sum(e['geometric']==e[name] for e in cases),
                    learned=sum(e['predictions'][name]['top'][0]==e[name] for e in cases),
                    learned_top_two=sum(e[name] in e['predictions'][name]['top'] for e in cases),
                    mean_confidence=round(mean(e['predictions'][name]['confidence'] for e in cases), 3))
        for name in ('touch','loss','advanced'):
            err = lambda p, truth: (p-float(truth))**2
            scores[name] = dict(rate=round(mean(e['outcomes'][name] for e in subset),4),
                predicted=round(mean(e['risks'][name] for e in subset),4),
                brier=round(mean(err(e['risks'][name],e['outcomes'][name]) for e in subset),4),
                button_mean_brier=round(mean(err(fit['means'][e['button']][name],e['outcomes'][name]) for e in subset),4))
        report[k] = dict(requests=len(subset), **scores)
    return report


def main():
    OUT.mkdir(exist_ok=True)
    assert read(CHAMPION/'decision.json')['qualified']
    groups = {s:sorted(CHAMPION.glob(s+'-*/challenger/match-*.json')) for s in ('screen','confirmation')}
    assert len({p.name for ps in groups.values() for p in ps}) == 80
    frozen_json(OUT/'design.json',dict(geometry='Held heading and projected teammate motion',
        learned='Separate previously frozen native-target and next-teammate models, plus five-second completion, advancement and own-half turnover forecasts. Score every eligible fresh own-half request, using all recorded subsequent decisions. Evaluate each independent forty; compare action-specific Brier scores to historical button frequencies.'))
    report = {}
    for name, paths in groups.items():
        with ProcessPoolExecutor(2) as pool:
            events = [event for batch in pool.map(label, paths) for event in batch]
        report[name] = summarize(events)
        save(OUT/'results.json', report)
        print(name, report[name]['all'], flush=True)


if __name__ == '__main__':
    main()
