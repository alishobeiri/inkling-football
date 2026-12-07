"""Check an existing hard-game scoring critic, and recalibrate it on later hard matches."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from compare_clean_defenses import frozen_json
from fit_crowded_regain_warning import fixtures
from fit_receipt_field_value import examples,fit
from play_crowded_warning import read
from receipt_field_value import scores
from study_second_defender import OUT,files
from test_receipt_outlet_matches import STUDY

DEST=OUT/'five-second-value'


def assess(rows,model):
    x=np.array([a for a,_ in rows])
    y=np.array([b for _,b in rows])
    z=np.clip((x-model['mean'])/model['scale'],-4,4)
    pred=1/(1+np.exp(-np.clip(z@np.asarray(model['weights']).T+model['bias'],-30,30)))
    assert np.allclose(pred[0],scores(x[0],model))
    return dict(windows=len(x),observed=y.mean(0).tolist(),predicted=pred.mean(0).tolist(),
                brier=((pred-y)**2).mean(0).tolist(),constant_brier=((np.array(model['rates'])-y)**2).mean(0).tolist())


def main():
    DEST.mkdir(exist_ok=True)
    past=fixtures()
    roles={p.name for ps in files().values() for p in ps}
    assert not roles.intersection(p.name for ps in past.values() for p in ps)
    frozen_json(DEST/'design.json',dict(source=str(STUDY/'field-value.json'),
        fixtures={n:[p.name for p in ps] for n,ps in past.items()},
        method='Compare the frozen fifteen-second next-goal probability model to a refit on 120 disjoint older hard fixtures. Select on 40 separate older fixtures by added Brier skill for scoring and double-weighted concessions; evaluate on 80 more. Use the chosen frozen critic to value the state reached five seconds after each defensive decision, and train a second action-ranking head with three quarters weight on this five-step (seconds) return and one quarter on the full observed 20-second return. Evaluate recommendations on actual outcomes on both held cohorts.'))
    with ProcessPoolExecutor(3) as pool:
        data={stage:[r for _,g in pool.map(examples,paths) for r in g] for stage,paths in past.items()}
    prior=read(STUDY/'field-value.json')
    revised=fit(data['train'])
    models={'older':prior,'refitted':revised}
    tune={name:assess(data['tune'],m) for name,m in models.items()}
    selected=min(models,key=lambda n:tune[n]['brier'][0]+2*tune[n]['brier'][1])
    model=models[selected]
    frozen_json(DEST/'critic.json',{k:model[k] for k in ('mean','scale','bias','weights','rates')})
    report=dict(selected=selected,tune=tune,held={name:assess(data['held'],m) for name,m in models.items()})
    frozen_json(DEST/'calibration.json',report)
    print('Held hard games',report,flush=True)


if __name__=='__main__':
    main()
