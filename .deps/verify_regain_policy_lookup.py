"""Compare complete kickoff-to-whistle matches against predictions from the single-action branches."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import shutil
import subprocess

from bootstrap_support_role import wait
from compare_dribble_pursuit import CACHE
from finish_regain_pass_or_carry import OUT
from match_store import load_match,save
from play_crowded_warning import read
from play_regain_return_matches import LIVE
from qualify_inkling import ROOT,file_hash
from score_regain_match_policy import HELD,POLICY,all_paths,data


def check(job):
    from verify_evaluation import verify
    path,case,pick,group,original_path=job
    result=verify(path,CACHE);g=load_match(path);r,=read(OUT/group/path.name.replace('match-','seed-'))['records']
    assert result['score']==g['score']==case['scores'][pick]
    offers=[z for z in g['decisions'] if 'regain_match_read' in z]
    assert len(offers)==1 and offers[0]['reply']==pick and offers[0]['frame']==case['tick']
    original=load_match(original_path)
    prefix=''.join(z['reply'] for z in original['decisions'][:case['tick']])
    suffix=r['buttons'] if pick!=case['tag']['original'] else ''.join(z['reply'] for z in original['decisions'][case['tick']:])
    assert ''.join(z['reply'] for z in g['decisions'])==prefix+suffix
    result['opening_button']=pick;result['changed']=pick!=case['tag']['original']
    return result


def main():
    candidate=LIVE/'one-off/player'
    wait(candidate.parent/'candidate.json');name=read(candidate.parent/'candidate.json')['name']
    folder=OUT/'from-kickoff-lookup-check';folder.mkdir(exist_ok=True)
    for f in ('features.json','sampler-checkpoint.txt','tactics.txt'):
        if not (folder/f).exists():shutil.copyfile(candidate/f,folder/f)
        assert file_hash(folder/f)==file_hash(candidate/f)
    eligible=[];paths=all_paths()
    for group in HELD:
        label='trained-'+group if name=='adapter' else group+'-forecast-120' if name=='forecast' else group+'-geometry'
        source=POLICY/(label+'-choices.json');wait(source)
        picks={r['seed']:r['button'] for r in read(source)}
        origins={int(p.stem[6:]):p for p in paths[group]}
        for r in data(group):
            if r['tag']:eligible.append((folder/f"match-{r['seed']}.json",r,picks[r['seed']],group,origins[r['seed']]))
    ranked=sorted(eligible,key=lambda x:sha256(f"end to end check {x[1]['seed']}".encode()).digest())
    jobs=[]
    for changed in (True,False):
        jobs.extend(x for x in [z for z in ranked if (z[2]!=z[1]['tag']['original'])==changed][:3])
    assert jobs
    import sys
    if '--native' not in sys.argv:
        with (folder/'evaluation.log').open('a') as log:
            subprocess.run([str(ROOT/'.training/bin/python'),str(ROOT/'evaluate_inkling.py'),str(folder),
                '--view','12','--interval','1','--cache',str(CACHE),'--checkpoint',str(folder/'sampler-checkpoint.txt'),
                '--difficulty','hard','--diagnostic','--seeds',*[str(j[1]['seed']) for j in jobs]],stdout=log,stderr=log,check=True)
        # The native GRF module is installed in the simulator interpreter.
        subprocess.run([str(ROOT/'.football/bin/python'),__file__,'--native'],check=True)
        return
    with ProcessPoolExecutor(2) as pool:proofs=list(pool.map(check,jobs))
    save(folder/'verified-lookup.json',dict(player=name,games=proofs))
    print('Full kickoff replays agree',len(proofs),sum(x['verified_decisions'] for x in proofs),flush=True)


if __name__=='__main__':
    main()
