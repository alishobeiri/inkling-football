"""Freeze opening observations, fit paired final-score advantages, and score actual Inkling replies."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
from bootstrap_support_role import wait
from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import qualifies
from expand_regain_pass_returns import sources
from finish_regain_pass_or_carry import OUT, first
from forward_pass_value import predictions
from match_analysis import score_totals
from match_store import load_match,save
from play_crowded_warning import read
from rank_passes_at_full_time import fit, outcomes, WEIGHTS
from regain_pass_or_carry import SYSTEM, context
from regain_match_read import wording
from study_second_defender import files
from test_counterattack_outlet_context import cached_player

POLICY=OUT/'rank-and-prompt'
TRAIN=('train','replayed','separate')
HELD=('validation','confirmation','reserved')


def all_paths():
    return {**files(),**sources()}


def prepare():
    POLICY.mkdir(exist_ok=True)
    frozen_json(POLICY/'design.json',dict(system=SYSTEM,
        method='Hold all ordinary actions except one optional choice. Compare the plain geometry menu, and the menu with a prediction learned from paired final scores indicating the incremental goals, goals against, wins and clean wins for passing over carrying. Use 5-fold cross-fitted forecasts for prompt selection within the 120 training games. Train an initial 40-only reference head and the expanded 120-fixture model. Select ridge penalty using held-fold squared error versus a constant training mean (penalties 10, 40, 160). Select the plain or expanded forecast context on training-only cross-fitted actual hosted decisions. Score held decisions by mapping the single chosen action to its independently verified continuation to full time. Report on all fixtures including those without an offer. Separately compare a Tinker adapter optimized on terminal rewards.'))
    for name,ps in all_paths().items():
        dest=POLICY/(name+'-openings.json')
        if dest.exists():continue
        result=[]
        for p in ps:
            g=load_match(p);case=first(g['decisions'])
            result.append(dict(seed=g['seed'],tick=case[0] if case else None,tag=case[1] if case else None,score=g['score']))
        frozen_json(dest,result)


def data(name):
    wait(OUT/(name+'.json'))
    rows=read(POLICY/(name+'-openings.json'))
    for r in rows:
        packet=read(OUT/name/f"seed-{r['seed']}.json")
        if r['tag'] is None:
            assert not packet['records'] and r['score']==packet['score'];continue
        a,=packet['records'];tag=r['tag']
        native=a['tag']
        assert a['tick']==r['tick'] and a['current']==r['score']
        assert {k:v for k,v in native.items() if k!='x'}=={k:v for k,v in tag.items() if k!='x'}
        # The simulator and trainer have different math runtimes. Confirm that
        # only floating-point roundoff separates their unrounded numeric features.
        assert np.allclose(native['x'],tag['x'],rtol=0,atol=1e-12) and context(native)==context(tag)
        scores={tag['original']:a['current'],a['alternate_button']:a['alternate']}
        r.update(x=tag['x'],scores=scores,delta=(outcomes(scores[tag['passing']])-outcomes(scores[tag['carry']])).tolist(),
                 short=a['short'],verified=a['verified_alternative_ticks'])
    return rows


def fitted(rows):
    rs=[r for r in rows if r['tag']]
    rng=np.random.default_rng(432922);ids=sorted(r['seed'] for r in rs);rng.shuffle(ids)
    groups={s:i%5 for i,s in enumerate(ids)}
    # Normalize MSE by a common training-set scale to avoid letting goals dominate binary outcomes.
    scale=np.maximum(.2,np.std([r['delta'] for r in rs],axis=0))
    choices=[]
    for penalty in (10,40,160):
        estimates={}
        for i in range(5):
            a=[r for r in rs if groups[r['seed']]!=i];b=[r for r in rs if groups[r['seed']]==i]
            h=fit(a,penalty)
            estimates.update(zip([r['seed'] for r in b],predictions([r['x'] for r in b],h).tolist(),strict=True))
        error=np.mean([np.mean(((np.array(estimates[r['seed']])-r['delta'])/scale)**2) for r in rs])
        choices.append((float(error),-penalty,estimates))
    error,minus_penalty,estimates=min(choices,key=lambda x:x[:2])
    return dict(penalty=-minus_penalty,cv_error=error,head=fit(rs,-minus_penalty)),estimates


def hosted(name,rows,cache,estimates=None,system=SYSTEM):
    dest=POLICY/(name+'-choices.json')
    def pick(r):
        tag=r['tag']
        if tag is None:return dict(seed=r['seed'],button=None)
        text=context(tag,wording(estimates[r['seed']]) if estimates is not None else None)
        button=cache.choose(text,system)
        assert button in tag['options']
        return dict(seed=r['seed'],button=button)
    with ThreadPoolExecutor(6) as pool:picks=list(pool.map(pick,rows))
    frozen_json(dest,picks)
    return {x['seed']:x['button'] for x in picks}


def assess(rows,picks):
    chosen=[];changes=0;passes=0
    for r in rows:
        k=picks[r['seed']];tag=r['tag']
        if tag:
            chosen.append(r['scores'][k]);changes+=k!=tag['original'];passes+=k==tag['passing']
        else:
            assert k is None;chosen.append(r['score'])
    a,b=score_totals([r['score'] for r in rows]),score_totals(chosen)
    return dict(fixtures=len(rows),openings=sum(bool(r['tag']) for r in rows),changes=changes,passes=passes,
                current=a,policy=b,qualified=bool(changes and qualifies(a,b)))


def rank(s):
    a,b=s['current'],s['policy']
    delta=np.array([b[k]-a[k] for k in ('goals_for','goals_against','wins','clean_wins')])
    return s['qualified'],float(delta@WEIGHTS),delta[3],-delta[1]


def sample_plain():
    prepare();ps=all_paths();cache=cached_player(next(iter(ps.values()))[0].parent)
    try:
        for k in (*TRAIN,*HELD):
            rs=read(POLICY/(k+'-openings.json'))
            hosted(k+'-geometry',rs,cache)
    finally:
        cache.db.close()
        for x in cache.specialists.values():x.db.close()


def geometry(name):
    wait(POLICY/(name+'-geometry-choices.json'))
    return {r['seed']:r['button'] for r in read(POLICY/(name+'-geometry-choices.json'))}


def numeric(rs,est,margin=.35):
    picks={}
    for r in rs:
        t=r['tag']
        if not t:picks[r['seed']]=None;continue
        value=float(np.dot(est[r['seed']],WEIGHTS))
        picks[r['seed']]=t['original'] if abs(value)<margin else t['passing'] if value>0 else t['carry']
    return picks


def main():
    wait(POLICY/'reserved-openings.json')
    cache=cached_player(files()['train'][0].parent)
    try:
        small,expanded=None,None
        for groups,label in [(['train'],'40'),(TRAIN,'120')]:
            rs=[r for g in groups for r in data(g)]
            model,cv=fitted(rs)
            frozen_json(POLICY/('fit-'+label+'.json'),model)
            geo={k:v for g in groups for k,v in geometry(g).items()}
            score=assess(rs,hosted('cross-fitted-'+label,rs,cache,cv))
            plain=assess(rs,geo);which='forecast' if rank(score)>rank(plain) else 'geometry'
            frozen_json(POLICY/('training-selection-'+label+'.json'),dict(forecast=score,geometry=plain,selected=which))
            if label=='40':small=model
            else:expanded=model;selected=which
        results={}
        for g in HELD:
            rs=data(g)
            modes={'geometry':assess(rs,geometry(g))}
            for key,model in [('40',small),('120',expanded)]:
                v={r['seed']:predictions(r['x'],model['head']).tolist() for r in rs if r['tag']}
                modes['numeric'+key]=assess(rs,numeric(rs,v))
                modes['forecast'+key]=assess(rs,hosted(g+'-forecast-'+key,rs,cache,v))
            modes['selected']=modes['geometry' if selected=='geometry' else 'forecast120']
            results[g]=modes
            frozen_json(POLICY/(g+'-result.json'),modes)
            print(g,selected,modes['selected'],flush=True)
        frozen_json(POLICY/'decision.json',dict(selected=selected,qualified=all(b['selected']['qualified'] for b in results.values()),groups=results))
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()


if __name__=='__main__':
    if sys.argv[1:]==['--plain']:sample_plain()
    else:main()
