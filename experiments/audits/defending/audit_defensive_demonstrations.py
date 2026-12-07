"""Count which actual defender decisions receive only two suggested buttons in verified hard games."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import sqlite3

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from defensive_demonstration_context import SCOUT, eligible, geometry
from match_store import load_match, save
from measure_first_defender_action_values import OUT as VALUES, MATCHES, FRESH
from play_crowded_warning import read
from player_context import messages_at
from sampling_protocol import defense_sampler, policy_id

OUT=MATCHES/'live-field-beside-the-defensive-recommendation'


def inspect(path):
    game=load_match(path);rows=game['decisions'];fs=game['features']
    db=sqlite3.connect(f'file:{CACHE.resolve()}?mode=ro',uri=True)
    checkpoint=(path.parent/'sampler-checkpoint.txt').read_text().strip()
    @lru_cache(maxsize=1024)
    def answer(system,text):
        pid=policy_id(defense_sampler(fs,system,checkpoint),system)
        result=db.execute('select result from decisions where policy=? and observation=?',(pid,text)).fetchone()
        assert result
        return json.loads(result[0])['key']
    first=next((i for i,r in enumerate(rows+[{'state':game['final_state']}]) if r['state']['score'][1]),None)
    counts=Counter(); suggestions=defaultdict(Counter);last_seen=set()
    try:
        for t,row in enumerate(rows[:first]):
            s=row['state'];side,owner=s['possession']
            if s['mode']!='normal' or side!=1 or owner<=0 or s['ball'][0]>=0 or not s['active']:
                continue
            counts['opponent_carry_decisions']+=1
            near=eligible(s)
            counts['within_test_region']+=near
            system,text=[m['content'] for m in messages_at(game,t)]
            if not (m:=SCOUT.fullmatch(text)):
                continue
            assert answer(system,text)==row['reply']
            counts['two_suggestions_only']+=1
            if not near or row['reply'] not in m.groups()[1:]:
                continue
            f=geometry(s)
            if not f:
                continue
            counts['eligible_suggestion_ticks']+=1
            z=suggestions[text];z['ticks']+=1
            z['goal_side']+=f['dx']>=1;z['chasing']+=f['dx']<=-1
            z['closer_to_ball']+=f['gap']<f['helper_gap'];z['another_closer']+=f['gap']>=f['helper_gap']
            if first is not None and first-t<=30:
                last_seen.add('in_final_three_seconds')
            if first is not None and first-t<=80:
                last_seen.add('in_final_eight_seconds')
        counts['first_concession']=first is not None
        for key in last_seen:
            counts[key]+=1
        return dict(seed=game['seed'],counts=counts,suggestions=suggestions)
    finally:
        db.close()


def summarize(records):
    counts=Counter()
    prompts=defaultdict(Counter)
    for r in records:
        counts.update(r['counts'])
        for text,n in r['suggestions'].items():
            prompts[text].update(n)
    return dict(fixtures=len(records),**counts,distinct_two_button_texts_in_region=len(prompts),
        ticks_with_text_seen_both_goal_side_and_chasing=sum(c['ticks'] for c in prompts.values() if c['goal_side'] and c['chasing']),
        ticks_with_text_seen_both_closest_and_with_closer_teammate=sum(c['ticks'] for c in prompts.values() if c['closer_to_ball'] and c['another_closer']))


def main():
    OUT.mkdir(exist_ok=True)
    groups={g:read(VALUES/'design.json')[g] for g in ('screen','confirmation','fresh')}
    frozen_json(OUT/'audit-design.json',dict(groups=groups,method=(
        'Reconstruct the actual last model prompt while the score is clean and an opposing outfielder '
        'controls the ball in our half in open play. Verify the returned native key for every two-button '
        'demonstration text against the original checkpoint, system, observation and cache. Count games '
        'with an eligible prompt before the first concession separately from repeated ticks.')))
    total=[]; report={}
    for group,blocks in groups.items():
        dest=OUT/f'{group}-audit.json'
        if dest.exists():
            records=read(dest)
        else:
            paths=[]
            for i,seeds in enumerate(blocks,1):
                f=FRESH/f'block-{i}' if group=='fresh' else MATCHES/f'{group}-{i}'/'challenger'
                assert sorted(r['seed'] for r in read(f/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
                paths.extend(f/f'match-{s}.json' for s in seeds)
            with ProcessPoolExecutor(2) as pool:
                records=list(pool.map(inspect,paths))
            save(dest,records)
        total.extend(records);report[group]=summarize(records)
        save(OUT/'prompt-coverage.json',report)
        print(group,report[group],flush=True)
    report['all']=summarize(total)
    save(OUT/'prompt-coverage.json',report)


if __name__=='__main__':
    main()
