"""Check whether displayed receiver probabilities match observed touches on distinct hard seeds."""
from collections import defaultdict
import numpy as np
from learn_delivery_receivers import OUT,probs
from measure_delivery_alternatives import OUT as STUDY, fixtures
from match_store import save
from play_crowded_warning import read


def main():
    models=read(OUT/'model.json')['teammate']['heads'];bins=defaultdict(list)
    for stage in ('screen','confirm'):
        for path in fixtures()[stage]:
            rec=read(STUDY/stage/path.name)['records']
            with np.load(OUT/stage/(path.stem+'.npz')) as d:
                for k,h in enumerate(models):
                    take=(d['keys']==k)&(d['labels'][:,1]>=0);indices=np.flatnonzero(take);x=d['x'][take];m=d['mask'][take];y=d['labels'][take,1]
                    if not len(y):continue
                    z=np.clip((x-h['mean'])/h['scale'],-4,4);p=probs(z,m,h['weights']);order=np.argmax(p,axis=1)
                    for ix,hat,obs,old,v in zip(indices,order,y,d['original'][take],p.max(1),strict=True):
                        geom=rec[ix//3]['routes'];room=next(iter(geom.values()))['features'][2] if geom else None
                        keys=['all','button_'+('p','l','h')[k], 'confidence_'+str(min(4,int(v*5)))]
                        if room is not None:keys.append('challenger_under_2m' if room<2 else 'at_least_2m')
                        for name in keys:bins[name].append((float(v),int(hat==obs),int(old==obs)))
    def stats(v):
        arr=np.asarray(v);return dict(n=len(arr),mean_top_prediction=round(float(arr[:,0].mean()),4),learned_accuracy=round(float(arr[:,1].mean()),4),geometry_accuracy=round(float(arr[:,2].mean()),4))
    result={k:stats(v) for k,v in bins.items()};save(OUT/'calibration.json',result);print(result,flush=True)

if __name__=='__main__':main()
