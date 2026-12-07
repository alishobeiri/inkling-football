"""Give hosted Inkling the learned pass estimates throughout complete hard fixtures."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import shutil
import subprocess
import sys

from audit_short_pass_aim import observer
from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import qualifies
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from fit_crowded_regain_warning import LEDGER
from match_analysis import score_totals
from match_store import load_match, save
from measure_delivery_alternatives import OUT as STUDY, fixtures, play as physical_play
from pass_delivery_value import SYSTEM
from play_crowded_warning import read
from qualify_full_time_pass_value import play as run_fixtures
from qualify_inkling import ROOT,file_hash
from report_hard_outlet_iteration import differences

RANKED='--recipients' in sys.argv
OUT=(STUDY/'receiver-at-contact' if RANKED else STUDY)/'full-hard-matches'
PREVIOUS=LEDGER/'examples-of-defensive-recovery/full-hard-matches/independent-eighty'
BLOCK='second' if RANKED else 'first'


def play(stage, arm, profile, blocks, root):
    # Completed archives can be independently verified after an interrupted scoring process.
    for j,seeds in enumerate(blocks,1):
        folder=root/f'{stage}-{j}'/arm
        if (folder/'verified-decisions.json').exists():continue
        if all((folder/f'match-{n}.json').is_file() for n in seeds):
            assert file_hash(folder/'features.json')==file_hash(profile/'features.json')
            spec=read(folder/'settings.json')
            assert spec['scenario']=='11_vs_11_hard_stochastic' and spec['interval']==1
            assert sorted(int(p.stem[6:]) for p in folder.glob('match-*.json'))==seeds
            subprocess.run([str(ROOT/'.football/bin/python'),str(ROOT/'.deps/play_hard_defense_rl.py'),'--verify',str(folder)],check=True)
    run_fixtures(stage,arm,profile,blocks,root)


def design():
    OUT.mkdir(exist_ok=True);base=LEDGER/read(LEDGER/'selection.json')['player'];candidate=OUT/'player'
    spec=OUT/'design.json'
    if spec.exists():base=LEDGER/read(spec)['base']
    else:
        cohorts={'screen':[], 'fresh':[]}
        for j in (1,2):
            d=PREVIOUS/f'{BLOCK}-{j}'/'current'
            seeds=sorted(int(p.stem[6:]) for p in d.glob('match-*.json'))
            assert len(seeds)==20 and file_hash(d/'features.json')==file_hash(base/'features.json')
            assert sorted(r['seed'] for r in read(d/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
            cohorts['screen'].append(seeds)
        used={int(p.stem[6:]) for p in (LEDGER.parents[1]).rglob('match-*.json') if p.stem[6:].isdigit()}
        dev={int(p.stem[6:]) for paths in fixtures().values() for p in paths}
        assert not (set(sum(cohorts['screen'],[])) & dev)
        rng=Random('paired pass delivery value hard fixtures replication 2026-12-04 '+BLOCK); fresh=[]
        while len(fresh)<40:
            seed=rng.randrange(1000000,1900000000)
            if seed not in used and seed%2==len(fresh)%2:used.add(seed);fresh.append(seed)
        cohorts['fresh']=[sorted(fresh[:20]),sorted(fresh[20:])]
        frozen_json(spec,dict(base=str(base.relative_to(LEDGER)),groups=cohorts,method='Evaluate a fixed three-button value model, with actual hosted two-button choices at every eligible opportunity and the incumbent from kickoff. Forty hard fixtures from a previously played original series are disjoint from all pass modeling positions. Verify every action and state. A candidate must preserve wins, clean wins, and goal difference, concede no more and strictly improve either clean wins or concessions. If it passes, repeat on forty newly drawn hard seeds before promotion.'))
    if not (STUDY/'model.json').exists():return
    m=read(STUDY/'model.json');fs=read(base/'features.json');fs['lead_contact']['pass_delivery']=dict(system=SYSTEM,heads=m['heads'],cut=m['cut'])
    if RANKED:
        fs['lead_contact']['pass_delivery']['recipient_heads']=read(STUDY/'receiver-at-contact/model.json')['teammate']['heads']
        frozen_json(OUT/'context.json',dict(method='Keep the five-second probability models and threshold fixed. Show the two likely physical receivers conditional on reaching a teammate, the leading receiver’s territory and pressure, plus danger and progress. Suppress an alternative if its leading receiver is offside or a loft heads back toward goal. Compare against the verified original player on 40 distinct fixtures and require a separate new forty before selection.'))
    candidate.mkdir(exist_ok=True);frozen_json(candidate/'features.json',fs)
    for n in ('tactics.txt','sampler-checkpoint.txt'):
        if not (candidate/n).exists():shutil.copyfile(base/n,candidate/n)
        assert file_hash(base/n)==file_hash(candidate/n)
    return base,candidate,read(spec)['groups']


def audit(job):
    orig,path=job;g=load_match(orig);candidate=load_match(path);seed=g['seed']; assert candidate['seed']==seed
    rs=candidate['decisions']; tags=[r for r in rs if r.get('pass_delivery')];changed=[r for r in tags if r['reply']!=r['pass_delivery']['original']]
    rec=dict(seed=seed,current=g['score'],forecast=candidate['score'],offers=len(tags),changes=len(changed),
             buttons=Counter(r['pass_delivery']['original']+'->'+r['reply'] for r in changed))
    for i,(r,s) in enumerate(zip(g['decisions'],rs,strict=True)):
        assert r['state']==s['state']
        if r['reply']!=s['reply']:
            assert s['pass_delivery']['original']==r['reply'] and s['pass_delivery']['alternative']==s['reply'];break
    else:
        assert g['score']==candidate['score'] and not changed
        return rec
    if i+50>=len(rs) or not rec['changes']:return rec
    api=observer()
    from football_loop import state
    with TemporaryDirectory() as folder,simulator_slot():
        env,keys,ids=setup(g,orig)
        try:
            raw=env.reset()[0]
            for r in g['decisions'][:i]:raw=env.step(ids[r['action']])[0][0]
            assert state(raw,12,g['features'])==rs[i]['state']; snap=env.get_state()
            rec['first_choice']=dict(tick=i,context=__import__('player_context').messages_at(candidate,i)[1]['content'],arms={})
            for name,rows,fs in [('current',g['decisions'],g['features']),('forecast',rs,candidate['features'])]:
                original=rows[i]['reply'];raw,arm=physical_play(env,api,Path(folder)/'trace',snap,rows,i,original,keys,ids)
                assert state(raw,12,fs)==rows[i+50]['state'];rec['first_choice']['arms'][name]=dict(button=original,**arm)
        finally:env.close()
    return rec


def test(stage,base,candidate,blocks):
    if stage=='fresh':
        with ThreadPoolExecutor(2) as pool:
            jobs=[pool.submit(play,stage,name,p,blocks,OUT) for name,p in [('current',base),('forecast',candidate)]]
            for job in jobs:job.result()
    else:play(stage,'forecast',candidate,blocks,OUT)
    if Path(sys.executable).resolve()!= (ROOT/'.football/bin/python').resolve():
        args=[str(ROOT/'.football/bin/python'),__file__,'--audit-stage',stage]
        if RANKED:args.append('--recipients')
        subprocess.run(args,check=True)
        return read(OUT/(stage+'.json'))['passed']
    return audit_stage(stage,blocks)


def audit_stage(stage,blocks):
    jobs=[]
    for j,seeds in enumerate(blocks,1):
        current=(PREVIOUS/f'{BLOCK}-{j}' if stage=='screen' else OUT/f'{stage}-{j}')/'current'
        for seed in seeds:
            name=f'match-{seed}.json';jobs.append((current/name,OUT/f'{stage}-{j}'/'forecast'/name))
    with ProcessPoolExecutor(3) as pool:rs=list(pool.map(audit,jobs))
    totals={a:score_totals([r[a] for r in rs]) for a in ('current','forecast')}
    passed=bool(sum(r['changes'] for r in rs) and qualifies(*totals.values()))
    report=dict(totals=totals,passed=passed,offers=sum(r['offers'] for r in rs),changes=sum(r['changes'] for r in rs),
                changed_matches=sum(bool(r['changes']) for r in rs),pairs=rs,
                paired_intervals=differences([dict(current=r['current'],early_pass=r['forecast']) for r in rs]))
    frozen_json(OUT/(stage+'.json'),report);print(stage,totals,report['changes'],passed,flush=True);return passed


def main():
    if '--audit-stage' in sys.argv:
        stage=sys.argv[sys.argv.index('--audit-stage')+1]
        audit_stage(stage,read(OUT/'design.json')['groups'][stage]);return
    params=design()
    if '--design' in sys.argv:return
    base,candidate,cohorts=params; promoted=False
    if test('screen',base,candidate,cohorts['screen']):promoted=test('fresh',base,candidate,cohorts['fresh'])
    frozen_json(OUT/'decision.json',dict(promoted=promoted,groups={k:read(OUT/(k+'.json'))['totals'] for k in cohorts if (OUT/(k+'.json')).exists()}))
    ledger=read(LEDGER/'selection.json')
    if promoted:
        assert (LEDGER/ledger['player']).resolve() in (base.resolve(),candidate.resolve())
        ledger.update(player=str(candidate.relative_to(LEDGER.resolve())),prior_player=str(base.relative_to(LEDGER)),
                      feature_sha256=file_hash(candidate/'features.json'),selected='Compare pass deliveries before release',
                      reason='Improved clean wins or concessions with preserved win count and goal difference on each forty-match comparison.',
                      paired_report=str((OUT/'decision.json').relative_to(LEDGER.resolve())))
    ledger['latest_ranked_receivers' if RANKED else 'latest_delivery_choice']=str((OUT/'decision.json').relative_to(LEDGER.resolve()));save(LEDGER/'selection.json',ledger)

if __name__=='__main__':main()
