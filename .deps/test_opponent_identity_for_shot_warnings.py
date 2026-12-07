"""Fit the same physical shot forecast with the historical passer and shooter identities."""
import numpy as np
from compare_clean_defenses import frozen_json
from forecast_the_next_opponent_shooter import OUT as ORIGINAL, dataset, estimates, paths, warnings
from forecast_native_shots import fit
from hard_evals import read
from match_store import save

OUT=ORIGINAL/'opponent-tendencies'


def extend(data):
    meta,x=data
    shirts=np.arange(1,11)
    return meta,np.column_stack([x,(meta[:,2,None]==shirts).astype(float),(meta[:,3,None]==shirts).astype(float)])


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(source=read(ORIGINAL/'design.json')['groups'],
        method='Keep the same training samples, native shot labels, probability cuts, alert budgets, '
        'and two held-out groups. Add ten indicators for the possible shooter and ten for the current '
        'passer, which let the model learn this Hard opponent’s individual tendencies. Test against '
        'the position-only and distance-only models. A new cue requires the same positive-forecast '
        'minimum on the tuning set and on both held sets, and must also match or exceed correct '
        'position-only alerts at the same budget on each split.'))
    groups=paths();m,x=extend(dataset('train',groups['train']))
    carrier=m[:,2]==m[:,3]
    model={name:fit(x[mask],(m[mask,2]==m[mask,4]).astype(float)) for name,mask in [('carrier',carrier),('runner',~carrier)]}
    cols=list(range(x.shape[1]))
    frozen_json(OUT/'model.json',model)
    tune=extend(dataset('tune',groups['tune']))
    states,_=estimates(tune,model,cols)
    calibration={str(k):warnings(states,k) for k in (.04,.08,.12,.18,.24)}
    cut=next((float(k) for k,r in calibration.items() if r['named_early_shots']>=10 and r['correct']>=.15*r['alerts']),None)
    frozen_json(OUT/'threshold.json',dict(cut=cut,tuning=calibration))
    print('threshold',cut,calibration,flush=True)
    if cut is None:
        save(OUT/'decision.json',dict(advance=False,reason='Too few accurate advance warnings on tuning fixtures.'));return
    old=read(ORIGINAL/'models.json')
    reports={}
    for phase in ('screen','confirmation'):
        data=dataset(phase,groups[phase])
        states,err=estimates(extend(data),model,cols)
        got=warnings(states,cut);controls={}
        for name,columns in [('field',list(range(data[1].shape[1]))),('distances',[0,1])]:
            base,brier=estimates(data,old[name],columns)
            controls[name]=dict(warnings=warnings(base,0,got['alerts']),brier=brier)
        passed=bool(got['named_early_shots']>=8 and err<controls['distances']['brier'] and
                    all(got['alerts']==c['warnings']['alerts'] and got['correct']>=c['warnings']['correct']
                        for c in controls.values()))
        reports[phase]=dict(warnings=got,brier=err,comparators=controls,passed=passed)
        save(OUT/'results.json',reports);print(phase,reports[phase],flush=True)
    save(OUT/'decision.json',dict(advance=all(v['passed'] for v in reports.values())))


if __name__=='__main__':main()
