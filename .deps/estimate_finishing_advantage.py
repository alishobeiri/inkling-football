"""Estimate the return of changing the original button in exactly the same attack."""
from collections import Counter
import numpy as np

from collect_finishing_action_values import OUT
from compare_clean_defenses import frozen_json
from hard_evals import read
from match_store import save


def vector(row,k):
    usual=row['usual']
    # State-only geometry cancels when comparing action outcomes at the same tick.
    delta=np.subtract(row['options'][k]['x'][5:],row['options'][usual]['x'][5:])
    return np.r_[float(k!=usual),delta]


def net(arm):
    return arm['outcomes']['goals_for']-arm['outcomes']['goals_against']


def fit(rows):
    designs=[];targets=[];weights=[]
    for row in rows:
        options=row['options']
        for k in options:
            if k==row['usual']:
                continue
            designs.append(vector(row,k))
            targets.append(net(options[k])-net(options[row['usual']]))
            weights.append(1/(len(options)-1))
    x=np.array(designs);w=np.array(weights)
    scale=np.maximum(.1,np.sqrt(np.average(x*x,axis=0,weights=w)))
    z=x/scale
    b=np.linalg.solve(z.T@(w[:,None]*z)+8*np.eye(z.shape[1]),z.T@(w*np.array(targets)))
    return (b/scale).tolist()


def evaluate(rows,models):
    counts={k:Counter() for k in ('usual','candidate')}
    changed=0;errors=[];zero_errors=[]
    for row,b in zip(rows,models,strict=True):
        usual=row['usual'];options=row['options']
        values={k:float(vector(row,k)@b) for k in options}
        pick=max(sorted(values),key=values.get)
        if values[pick]<=.05:
            pick=usual
        changed+=pick!=usual
        counts['usual'].update(options[usual]['outcomes'])
        counts['candidate'].update(options[pick]['outcomes'])
        delta={k:net(v)-net(options[usual]) for k,v in options.items() if k!=usual}
        errors.append(sum((v-values[k])**2 for k,v in delta.items())/len(delta))
        zero_errors.append(sum(v*v for v in delta.values())/len(delta))
    a,b=counts.values()
    return dict(positions=len(rows),changed=changed,totals=counts,delta_mse=float(np.mean(errors)),
                zero_delta_mse=float(np.mean(zero_errors)),passed=bool(changed>=3 and np.mean(errors)<np.mean(zero_errors)
                    and b['goals_for']>a['goals_for'] and b['goals_against']<=a['goals_against']))


def main():
    frozen_json(OUT/'advantage-design.json',dict(method='Train on within-position eight-second goal difference for each '
        'alternative minus the original action. Reuse action-interaction features with a change intercept, '
        'weighted equally by position, normalized by feature RMS and ridge eight. Keep the original unless '
        'predicted improvement exceeds 0.05 net goals. No threshold search. Compare to zero predicted effect, '
        'checking per-seed cross-validation and a frozen second group. Because previous trials already inspected '
        'its aggregate outcome, a positive result on the second group also needs a separate public replay test '
        'with the actual hosted model and a new independent full-match confirmation.'))
    train,held=(read(OUT/(k+'-examples.json')) for k in ('fit','validation'))
    seeds={r['seed'] for r in train}
    assert not seeds.intersection(r['seed'] for r in held)
    loo={seed:fit([r for r in train if r['seed']!=seed]) for seed in seeds}
    coef=fit(train)
    reports=dict(fit=evaluate(train,[loo[r['seed']] for r in train]),validation=evaluate(held,[coef]*len(held)))
    save(OUT/'advantage-results.json',dict(reports=reports,coefficients=coef,
         advance_to_prompt=all(r['passed'] for r in reports.values())))
    for phase,r in reports.items():
        print(phase,r)


if __name__=='__main__':
    main()
