"""Test whether a switch hands control to goal-side cover even when the shirt is uncertain."""
from concurrent.futures import ProcessPoolExecutor
from statistics import mean
from time import sleep

from compare_clean_defenses import frozen_json
from match_store import load_match, save
from opponent_receiver import probabilities,weights
from play_crowded_warning import read
from replay_central_carry_cover import NEW, OLD, OUT as REPLAY, PASS
from short_pass_projection import projected
from switch_forecast import encode

OUT=REPLAY/'switch-to-goal-side-cover'


def one(job):
    name,path=job
    measured=read(REPLAY/name/path.name.replace('match-','seed-'))['records']
    if not measured:
        return []
    g=load_match(path)
    rows=g['decisions']
    cfg=g['features']['reachable_handoff']
    result=[]
    for r in measured:
        t=r['tick']
        s=rows[t]['state']
        tag=r['tag']
        x,mask=encode(s,rows[max(0,t-12):t])
        p=probabilities(x,mask,weights(cfg['path'],cfg['sha256']))
        assert int(p.argmax())==tag['forecast_switch']
        carrier_x=projected(s,'theirs',tag['carrier'],1)[0]
        good=[j for j,on in enumerate(s['ours_active']) if j not in (0,tag['actor']) and on and
              projected(s,'ours',j,1)[0]<=carrier_x]
        audit=r['audit']
        new=audit['switch_next_actor']
        side=bool(audit['switch_next_goal_side'] and new not in (0,tag['actor']))
        result.append(dict(seed=r['seed'],tick=t,probability=float(sum(p[j] for j in good)),
                           top_has_cover=tag['forecast_switch'] in good,top_confidence=tag['switch_probability'],
                           originally_offered='w' in tag['options'],native_next_shirt=new,
                           predicted_next_shirt=tag['forecast_switch'],puts_us_goal_side=side,
                           ordinary_puts_us_goal_side=audit['ordinary_next_goal_side']))
    return result


def report(records):
    c={}
    for name,items in [('all',records),('existing_offer',[r for r in records if r['originally_offered']]),
                       ('cover_probability_70pct',[r for r in records if r['probability']>=.7]),
                       ('additional_offers',[r for r in records if not r['originally_offered'] and r['probability']>=.7])]:
        if not items:
            c[name]=dict(cases=0)
            continue
        c[name]=dict(cases=len(items),exact_shirt=sum(r['native_next_shirt']==r['predicted_next_shirt'] for r in items),
                     goal_side_after_switch=sum(r['puts_us_goal_side'] for r in items),
                     goal_side_after_usual=sum(r['ordinary_puts_us_goal_side'] for r in items),
                     mean_forecast=mean(r['probability'] for r in items),
                     brier=mean((r['probability']-r['puts_us_goal_side'])**2 for r in items))
    return c


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(method='Sum the existing next-shirt forecast across active outfield '
        'teammates projected goal-side of the carrier on the next tick. Compare it to the observed position '
        'and shirt after an actual native switch, and to the alternative native step with the ordinary button. '
        'Report the original offer filter as well as a fixed 70% probability of handing control to cover. '
        'No game result or future position enters the prediction. This measures switch mechanics only.'))
    totals={}
    for name,study,stage in [('development',OLD,'screen'),('replication',PASS,'confirmation'),('prospective',NEW,'screen')]:
        while not (REPLAY/'results.json').exists() or name not in read(REPLAY/'results.json'):
            sleep(10)
        paths=sorted(study.glob(f'{stage}-*/current/match-*.json'))
        assert len(paths)==40
        with ProcessPoolExecutor(2) as pool:
            rs=[r for batch in pool.map(one,[(name,p) for p in paths]) for r in batch]
        totals[name]=report(rs)
        save(OUT/(name+'.json'),rs)
        save(OUT/'results.json',totals)
        print(name,totals[name],flush=True)


if __name__=='__main__':
    main()
