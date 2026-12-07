"""Evaluate a frozen field-value estimate against isolated full-match defensive action returns."""
from concurrent.futures import ProcessPoolExecutor
from math import sqrt
from random import Random
from statistics import mean
from time import sleep

from compare_clean_defenses import frozen_json
from complete_one_turnover_counterfactual import OUT as RETURNS
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from fit_first_touch_danger import sources
from match_store import load_match, save
from play_crowded_warning import read
from qualify_inkling import file_hash
from receipt_field_value import features, scores
from test_receipt_outlet_matches import STUDY
from trace_one_turnover_button_to_full_time import OUT as AUDIT, folders

OUT=RETURNS/'positional-reward-at-eight-seconds'
MODEL=STUDY/'field-value.json'


def gd(score):
    return score[0]-score[1]


def measure(job):
    from football_loop import state
    group,index,r=job
    tick=r['tick']
    if tick is None or 'eight_seconds' not in r['arms']['selected']:
        return
    old,new=folders(group,index)
    seed=r['seed']
    name=f'match-{seed}.json'
    h,d=(load_match(folder/name) for folder in (old,new))
    end=tick+80
    def archived(g,i):
        return g['final_state'] if i==len(g['decisions']) else g['decisions'][i]['state']
    states={'selected':archived(d,end)}
    if end<=r['until']:
        states['alternative']=archived(h,end)
    else:
        split=r['until']
        buttons=r['branch_buttons'][:end-split]
        assert len(buttons)==end-split
        with simulator_slot():
            env,keys,ids=setup(d,new/name)
            try:
                raw=env.reset()[0]
                for row in h['decisions'][:split]:
                    raw=env.step(ids[row['action']])[0][0]
                assert state(raw,12,d['features'])==archived(h,split)
                for key in buttons:
                    raw=env.step(ids[keys[key]])[0][0]
                states['alternative']=state(raw,12,d['features'])
            finally:
                env.close()
    model=read(MODEL)
    result={}
    for arm,s in states.items():
        measures=r['arms'][arm]
        assert s['score']==measures['eight_seconds']['score']
        goal,concede=scores(features(s),model)
        reaction=measures['eight_seconds']['reaction']
        current=gd(s['score'])
        z=dict(score_only=current,regain_and_box=current+.12*reaction['stable_regain_by_8s']-.05*reaction['box_before_regain'],
            positional=current+goal-concede,full_time=gd(measures['full_time']['score']))
        if 'thirty_seconds' in measures:
            z['thirty_seconds']=gd(measures['thirty_seconds']['score'])
        result[arm]=z
    return dict(seed=seed,tick=tick,delta={k:round(v-result['alternative'][k],8) for k,v in result['selected'].items()})


def summarize(rows):
    report={}
    for horizon in ('thirty_seconds','full_time'):
        obs=[r['delta'] for r in rows if horizon in r['delta']]
        if not obs:
            continue
        result={}
        for prediction in ('score_only','regain_and_box','positional'):
            residual=[(r[prediction]-r[horizon])**2 for r in obs]
            comparisons=[r for r in obs if abs(r[prediction])>1e-6 and r[horizon]!=0]
            result[prediction]=dict(rmse=round(sqrt(mean(residual)),4),informative_pairs=len(comparisons),
                signs_correct=sum(r[prediction]*r[horizon]>0 for r in comparisons))
        # One changed decision per fixture. Negative paired MSE differences favor the positional estimate.
        keyed=[(r['positional']-r[horizon])**2-(r['regain_and_box']-r[horizon])**2 for r in obs]
        rng=Random(51741)
        draws=sorted(mean(rng.choices(keyed,k=len(keyed))) for _ in range(2000))
        report[horizon]=dict(n=len(obs),predictors=result,positional_minus_regain_mse=round(mean(keyed),5),
            bootstrap95=[round(draws[49],5),round(draws[1949],5)])
    return report


def main():
    OUT.mkdir(exist_ok=True)
    groups=read(AUDIT/'design.json')['groups']
    old={int(p.stem[6:]) for p in sources()}
    assert len(old)==read(MODEL)['report']['matches'] and not old.intersection(s for bs in groups.values() for b in bs for s in b)
    frozen_json(OUT/'design.json',dict(model_sha256=file_hash(MODEL),groups=groups,method=(
        'Without fitting to these fixtures, add the frozen model’s probability of the next goal for minus '
        'against over 15 seconds to goal difference at 8 seconds. Compare this with the score alone and '
        'the existing regain/box reward for the same action pair. Predict isolated goal-difference changes '
        'at 30 seconds and full time. Count direction only when both prediction and outcome differ. Compare '
        'MSE on every usable fixture, bootstrap differences by fixture and report both held groups separately.')))
    results={}; rows_by_group={}
    for group,blocks in groups.items():
        dest=OUT/(group+'.json')
        if dest.exists():
            rows=read(dest)
        else:
            source=RETURNS/(group+'-complete.json')
            while not source.exists():
                sleep(10)
            complete={r['seed']:r for r in read(source)}
            jobs=[(group,i,complete[s]) for i,b in enumerate(blocks,1) for s in b]
            with ProcessPoolExecutor(2) as pool:
                rows=[r for r in pool.map(measure,jobs) if r]
            frozen_json(dest,rows)
        rows_by_group[group]=rows
        results[group]=summarize(rows)
        save(OUT/'results.json',results)
        print(group,results[group],flush=True)
    results['two_held_sets']=summarize(rows_by_group['confirmation']+rows_by_group['fresh'])
    save(OUT/'results.json',results)


if __name__=='__main__':
    main()
