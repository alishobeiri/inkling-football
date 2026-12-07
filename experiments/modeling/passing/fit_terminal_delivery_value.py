"""Shrink noisy paired final scores toward zero to identify pass changes worth offering."""
import numpy as np
from compare_clean_defenses import frozen_json
from finish_delivery_choice import OUT as BASE
from fit_delivery_alternatives import outcome
from match_analysis import score_totals
from match_store import load_match,save
from measure_delivery_alternatives import OUT as STUDY,fixtures
from pass_delivery_value import estimates,routes,value
from play_crowded_warning import read

OUT=BASE/'learned-final-goal-difference'


def collect(stage,model):
    examples=[]
    for p in fixtures()[stage]:
        e=read(BASE/stage/p.name.replace('match-','seed-'))['records'][0]
        if e['opportunities']:
            g=load_match(p);s=g['decisions'][e['tick']]['state'];tag=e['tag'];o,k=tag['original'],tag['alternative'];r=routes(s)
            a,b=[estimates(r[button],model['heads'][button]) for button in (o,k)]
            # All nine fields are known before pressing a button.
            e['x']=[int(o=='h'),int(k=='p'),int(k=='h'),-float(s['ball'][0]),int(s['score'][1]==0),
                    s['steps_left']/3000, float(np.clip(s['score'][0]-s['score'][1],-2,2))/2,
                    value(b)-value(a),b['loss']-a['loss']]
        examples.append(e)
    return examples


def measures(score):
    f,a=score;return np.array([f,a,float(f>a and a==0),float(f>a)])


def fit(rows):
    data=[e for e in rows if e['opportunities']];x=np.array([e['x'] for e in data]);mu=x.mean(0);scale=np.maximum(x.std(0),.20)
    z=np.column_stack((np.ones(len(data)),np.clip((x-mu)/scale,-3,3)))
    y=np.array([measures(e['alternative'])-measures(e['current']) for e in data]);penalty=np.diag([8]+[40]*x.shape[1]);w=np.linalg.solve(z.T@z+penalty,z.T@y)
    return dict(mean=mu.tolist(),scale=scale.tolist(),coef=w.tolist())


def predictions(e,m):
    x=np.array(e['x']);return np.r_[1,np.clip((x-m['mean'])/m['scale'],-3,3)] @ np.asarray(m['coef'])


def report(rs,m):
    scores={k:[] for k in ('current','hosted','value_gated')}; chosen=0;errors=[]
    for e in rs:
        a=e['current'];b=e['alternative'];scores['current'].append(a);use=bool(e['opportunities'] and e['chosen']==e['tag']['alternative']);scores['hosted'].append(b if use else a);keep=False
        if e['opportunities']:
            v=predictions(e,m);actual=measures(b)-measures(a);estimate=v[0]-v[1];obs=actual[0]-actual[1];errors.append((estimate,obs))
            keep=estimate>0 and v[1]<=0 and use
        chosen+=int(keep);scores['value_gated'].append(b if keep else a)
    stats={k:score_totals(v) for k,v in scores.items()};a,b=stats['current'],stats['value_gated'];qualifies=(chosen>=4 and b['goals_against']<=a['goals_against'] and b['clean_wins']>=a['clean_wins'] and b['wins']>=a['wins'] and b['goals_for']-b['goals_against']>=a['goals_for']-a['goals_against'] and (b['goals_against']<a['goals_against'] or b['clean_wins']>a['clean_wins']))
    return dict(n=len(rs),changed=chosen,totals=stats,passes=qualifies,paired_goal_difference_mse=float(np.mean([(p-o)**2 for p,o in errors])),zero_effect_mse=float(np.mean([o*o for _,o in errors])))


def main():
    OUT.mkdir(exist_ok=True);frozen_json(OUT/'design.json',dict(method='Fit four ridge-regression estimates to paired full-time goals for, goals against, winning and winning without conceding after one changed pass. Shrink the intercept toward no action effect and limit inputs to nine pre-kick measurements. Fit on 40 training fixtures. At decision time offer the learned alternative only if its expected goal difference is positive and expected concessions do not rise; Inkling can keep its original button. Require at least four changed choices, no reduction in wins, clean wins or goal difference, no extra conceded, and strictly better clean wins or concessions on each of the 20 tuning and 40 held fixtures before a full-game trial.'))
    if (BASE/'train.json').exists():
        risk=read(STUDY/'model.json');train=collect('train',risk);m=fit(train);frozen_json(OUT/'model.json',m)
        results={'train':report(train,m)}
        for stage in ('tune','confirm'):
            if (BASE/(stage+'.json')).exists():results[stage]=report(collect(stage,risk),m)
        save(OUT/'results.json',dict(groups=results,qualified=all(s in results and results[s]['passes'] for s in ('tune','confirm'))));print(results,flush=True)

if __name__=='__main__':main()
