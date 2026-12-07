"""Measure the defensive shape and the result of a short press after a central turnover."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from first_defender_at_loss import turnover
from match_store import load_match, save
from measure_first_touch_kick_window import observe
from play_crowded_warning import read
from probe_pressure_before_cross import HOLD, HORIZON, rollout
from qualify_coached_delivery import OUT as PLAYER
from qualify_hard_demonstration_read import OUT as REPEAT
from shot_preparation import metres

OUT = PLAYER/'first-defender-after-an-own-half-loss'/'short-press-and-defensive-cover'


def openings(rows, seed):
    eligible = []
    for t in range(1, len(rows)-HORIZON):
        info = turnover(rows,t)
        if info and info['width']<19 and info['depth']<36 and info['gap']<5:
            eligible.append((t, dict(info, actor=info['active'], mate=info['helper'])))
    Random(seed+828719).shuffle(eligible)
    chosen = []
    for row in eligible:
        if all(abs(row[0]-t)>=HORIZON for t,_ in chosen):
            chosen.append(row)
        if len(chosen)==4:
            break
    return sorted(chosen)


def shape(states, end, touches):
    s = states[min(HOLD, end-1)]
    # For initial support runners goal-side of the turnover, measure actual marking at 0.6 s.
    init = states[0]
    carrier = init['possession'][1]
    runners = [j for j,on in enumerate(init['theirs_active']) if j and on and j!=carrier
               and init['theirs'][j][0]<init['ball'][0] and abs(metres(init['theirs'][j])[1])<20]
    outfield = [metres(p) for j,p in enumerate(s['ours']) if j and s['ours_active'][j]]
    uncovered = sum(min(dist(metres(s['theirs'][j]),p) for p in outfield)>4 for j in runners)
    return dict(original_support_runners=len(runners),uncovered_runners=uncovered,
                goal_side_outfield=sum(p[0]<metres(s['theirs'][carrier])[0] for p in outfield),
                restart=states[end]['mode'] if end<len(states) else None)


def extract(job):
    group,path=job
    dest=OUT/group/path.name
    if dest.exists():
        return read(dest)
    api=observe()
    from football_loop import state
    g=load_match(path)
    fs=dict(g['features'],pressure={})
    rows=g['decisions']
    records=[]
    cases=openings(rows,g['seed'])
    if cases:
        with simulator_slot(), TemporaryDirectory() as tmp:
            env,keys,ids=setup(dict(g,features=fs),path)
            try:
                api.football_audit_reset_pose()
                raw=env.reset()[0]
                cursor=0
                for t,info in cases:
                    for r in rows[cursor:t]:
                        raw=env.step(ids[r['action']])[0][0]
                    cursor=t
                    assert state(raw,12,fs)==rows[t]['state']
                    snap=env.get_state()
                    arms={}
                    for arm in ('usual','personal','teammate'):
                        env.set_state(snap)
                        arms[arm]=rollout(env,api,Path(tmp)/'touches',rows,t,arm,info,fs,keys,ids,shape)
                    records.append(dict(seed=g['seed'],tick=t,info=info,arms=arms))
                    env.set_state(snap)
                    raw=env.unwrapped.observation()[0]
            finally:
                api.football_audit_open(None)
                api.football_audit_reset_pose()
                env.close()
    save(dest,records)
    return records


def scores(rows, arm):
    counts=Counter()
    for r in rows:
        a=r['arms'][arm]
        counts.update(regains=a['regain'] is not None,regains_by_2s=a['regain'] is not None and a['regain']<=20,
                      shots=a['shot'],goals_against=a['ga'],goals_for=a['gf'],
                      uncovered_runners=a['uncovered_runners'],goal_side_outfield=a['goal_side_outfield'])
    return counts


def main():
    groups={group:sorted(PLAYER.glob(group+'-*/challenger/match-*.json')) for group in ('screen','confirmation')}
    groups['transfer']=sorted(REPEAT.glob('screen-*/current/match-*.json'))
    assert all(len(paths)==40 for paths in groups.values()) and len({p.name for ps in groups.values() for p in ps})==120
    OUT.mkdir(parents=True,exist_ok=True)
    frozen_json(OUT/'design.json',dict(groups={k:[p.name for p in ps] for k,ps in groups.items()},
        method='Select up to four nonoverlapping open-play central turnovers per hard game from visible state only. '
        'Keep the clean-sheet, 36 m depth, 19 m width, 5 m defender radius fixed. Simulate the ordinary '
        'action, native personal Pressure and native Team Pressure from the same state. Release after six '
        'ticks or sooner on a change of possession or a stoppage. Replay the ordinary subsequent controls '
        'for five seconds. Verify the held and released buttons, unchanged ordinary endpoint, and actual '
        'shot or header touches. Compare goals, regains and the available cover for initial support runners.'))
    report={}
    for group,paths in groups.items():
        (OUT/group).mkdir(exist_ok=True)
        with ProcessPoolExecutor(2) as pool:
            rows=[r for batch in pool.map(extract,[(group,p) for p in paths]) for r in batch]
        report[group]={}
        for label,subset in [('all',rows),('goal_side',[r for r in rows if r['info']['ahead_of_ball']<-.5]),
                             ('behind',[r for r in rows if r['info']['ahead_of_ball']>.5]),
                             ('helper_closer',[r for r in rows if r['info']['helper_gap']+1<r['info']['gap']])]:
            report[group][label]=dict(positions=len(subset),arms={a:scores(subset,a) for a in ('usual','personal','teammate')})
        save(OUT/'physical-results.json',report)
        print(group,report[group]['all'],flush=True)


if __name__=='__main__':
    main()
