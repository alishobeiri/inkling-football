"""Compare full-time results at each fixture's first verified change to an outlet decision."""
from concurrent.futures import ProcessPoolExecutor

from bootstrap_support_role import wait
from match_analysis import score_totals
from match_store import load_match, save
from play_crowded_warning import read
from qualify_own_half_outlet_evidence import OUT
from report_hard_outlet_iteration import differences


def first(job):
    folder,pair=job
    seed=pair['seed']
    tick=pair['first']
    if tick is None:
        assert pair['current']==pair['challenger']
        return dict(**pair,kind='identical',status='identical',clean_at_first=False)
    path=folder/'challenger'/f'match-{seed}.json'
    game=load_match(path)
    row=game['decisions'][tick]
    tag=row['hard_game_read']
    ordinary=load_match(folder/'current'/path.name)['decisions'][tick]
    assert ordinary['state']==row['state'] and ordinary['reply']==tag['original']!=row['reply']
    gf,ga=row['state']['score']
    return dict(**pair,kind=tag['pass_situation'],status='ahead' if gf>ga else 'behind' if gf<ga else 'level',
                clean_at_first=ga==0,score_at_first=[gf,ga],buttons=[ordinary['reply'],row['reply']])


def summary(pairs):
    return dict(fixtures=len(pairs),
                arms={k:score_totals([r[k] for r in pairs]) for k in ('current','challenger')},
                changes=differences([dict(current=r['current'],early_pass=r['challenger']) for r in pairs]))


def main():
    data=[]
    report={}
    for stage in ('screen','confirmation'):
        wait(OUT/(stage+'.json'))
        result=read(OUT/(stage+'.json'))
        lookup={r['seed']:r for r in result['pairs']}
        jobs=[(OUT/f'{stage}-{i}',lookup[s]) for i,seeds in enumerate(read(OUT/'design.json')[stage],1) for s in seeds]
        with ProcessPoolExecutor(2) as pool:
            pairs=list(pool.map(first,jobs))
        assert len(pairs)==40
        data.extend(pairs)
        report[stage]=dict(overall=summary(pairs))
        for key in ('kind','status'):
            report[stage][key]={value:summary([r for r in pairs if r[key]==value]) for value in sorted({r[key] for r in pairs})}
        if stage=='confirmation':
            assert len(data)==len({r['seed'] for r in data})==80
            report['both']=summary(data)
        save(OUT/'full-results-by-first-difference.json',dict(groups=report,games=data,
            method='Group each paired fixture by score and fresh or pending kick at the first unequal button, when '
            'both players are still in exactly the same native state. The final score includes all later choices. '
            'The separate single-button branches isolate the first-button effect; these subgroups are descriptive.'))
        print(stage,report[stage]['overall']['arms'],flush=True)


if __name__=='__main__':
    main()
