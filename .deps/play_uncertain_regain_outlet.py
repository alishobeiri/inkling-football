"""Check calibrated delivery probabilities and test the resulting Inkling prompt from kickoff."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from random import Random
import shutil

from bootstrap_support_role import wait
from compare_clean_defenses import frozen_json
from finish_regain_pass_or_carry import OUT,KICK
from phase_controls import prompt_keys
from play_counterattack_assignment import CURRENT,stage
from play_crowded_warning import read
from play_regain_return_matches import LIVE
from qualify_inkling import ROOT,file_hash
from regain_delivery_read import OUTCOMES,SYSTEM,message,probabilities
from sampling_protocol import displayed_keys
from score_regain_match_policy import TRAIN,HELD,all_paths,assess,data
from test_counterattack_outlet_context import cached_player


TRIAL=LIVE/'uncertain-outlet'


def observed(group,seed):
    record,=read(OUT/'native-outlets'/group/f'match-{seed}.json')
    passed=record['arms']['pass']
    if not passed['kick']:return 'no_kick'
    touch=passed['first_after_kick']
    if not touch:return 'unknown_first_touch'
    if touch['side']==1:return 'opponent'
    return 'named_teammate' if touch['shirt']==record['forecast'] else 'other_teammate'


def fit():
    model=dict(all=Counter(),type=defaultdict(Counter),group=defaultdict(Counter))
    for group in TRAIN:
        for r in data(group):
            if tag:=r['tag']:
                y=observed(group,r['seed']);k=tag['passing']
                band='higher' if tag['kick_chance']>=.5 else 'lower'
                for bucket in (model['all'],model['type'][k],model['group'][k+'/'+band]):bucket[y]+=1
    return model


def check(model):
    c=cached_player(all_paths()['train'][0].parent);groups={}
    try:
        for group in HELD:
            rows=data(group)
            def sample(r):
                if not r['tag']:return dict(seed=r['seed'],choice=None)
                tag=r['tag'];text=message(tag,model);q=probabilities(tag,model)
                assert list(displayed_keys(text,prompt_keys(SYSTEM)))==tag['options'] and abs(sum(q.values())-1)<1e-8
                # The hosted action is obtained without access to the matching native result.
                return dict(seed=r['seed'],choice=c.choose(text,SYSTEM),probabilities=q)
            with ThreadPoolExecutor(5) as pool:picks=list(pool.map(sample,rows))
            frozen_json(TRIAL/(group+'-choices.json'),picks)
            qrows=[(s['probabilities'],observed(group,s['seed'])) for s in picks if s['choice'] is not None]
            score=assess(rows,{s['seed']:s['choice'] for s in picks})
            score['multiclass_brier']=sum(sum((q[o]-int(o==y))**2 for o in OUTCOMES) for q,y in qrows)/len(qrows)
            groups[group]=score
        frozen_json(TRIAL/'archived-check.json',groups)
    finally:
        c.db.close()
        for specialized in c.specialists.values():specialized.db.close()


def main():
    player=TRIAL/'player';player.mkdir(parents=True,exist_ok=True)
    wait(OUT/'native-outlets/report.json')
    manifest=TRIAL/'design.json'
    if not manifest.is_file():
        used={int(p.stem[6:]) for p in (ROOT/'runs').rglob('match-*.json') if p.stem[6:].isdigit()}
        for path in [LIVE/'design.json',LIVE/'while-level-or-behind/design.json',LIVE/'first-touch-turn/design.json']:
            candidate=read(path);used.update(n for g in ('screen','confirmation') for block in candidate[g] for n in block)
        rng=Random('hard eleven a side ground pass with uncertain delivery');seeds=[]
        while len(seeds)<80:
            n=rng.randrange(30000000,1900000000)
            if n not in used and n%2==len(seeds)%2:seeds.append(n);used.add(n)
        frozen_json(manifest,dict(screen=[sorted(seeds[:20]),sorted(seeds[20:40])],
            confirmation=[sorted(seeds[40:60]),sorted(seeds[60:])],
            method='The actual native first contact rarely confirmed the named teammate. Use the 120 training regains to fit counts by pass type and high or low estimated kick feasibility, smoothed by twelve broader training examples. Report the chance of no early physical kick, the named recipient getting the next touch, another teammate doing so, and the opponent receiving. The archived groups are descriptive because their aggregate native delivery reliability motivated this prompt. Select only by two disjoint prospective forties, each with no fewer wins, clean wins or goal difference and no extra concessions plus a strict clean-win or concession improvement. Offer the prompt once at the first eligible regain from the same frozen player.'))
    counts=fit()
    frozen_json(TRIAL/'delivery-counts.json',counts)
    fs=read(CURRENT/'features.json')
    fs['lead_contact']['regain_match_read']=dict(system=SYSTEM,kick=read(KICK)['models']['raw'],delivery_counts=counts)
    frozen_json(player/'features.json',fs)
    for f in ('tactics.txt','sampler-checkpoint.txt'):
        if not (player/f).exists():shutil.copyfile(CURRENT/f,player/f)
        assert file_hash(CURRENT/f)==file_hash(player/f)
    results={};design=read(manifest)
    with ThreadPoolExecutor(1) as pool:
        archived=pool.submit(check,counts)
        for name in ('screen','confirmation'):
            result=stage(name,design[name],root=TRIAL,participant=player,tag_name='regain_match_read')
            assert result['actions']['offers']<=40 and result['actions']['changes']==result['changed_matches']
            results[name]=result
            if not result['passed']:break
        archived.result()
    decision=dict(qualified=len(results)==2 and all(r['passed'] for r in results.values()),
                  candidate='Show the measured uncertainty of each pass request',
                  stages={k:r['totals'] for k,r in results.items()})
    frozen_json(TRIAL/'decision.json',decision);print(decision,flush=True)


if __name__=='__main__':main()
