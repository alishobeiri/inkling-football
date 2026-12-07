"""Measure genuine Inkling choices against three matched native outcomes at each wide attack."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from audit_contested_first_touches import PARENT,sources
from bootstrap_support_role import wait
from defensive_switch import SWITCH_RULES
from match_store import load_match,save
from phase_controls import keys_for
from play_crowded_warning import read
from pressure_controls import PRESSURE_RULES
from probe_pressure_before_cross import OUT
from sampling_protocol import MENU_SUFFIX
from test_counterattack_outlet_context import cached_player

SYSTEM=('You control @ and defend the left goal. A winger has the ball with a central passing option. '
        'Press with @ when you can challenge without exposing the middle. If a teammate can arrive sooner '
        'and the central runner has cover, you can call the teammate and keep your own run. '
        'Otherwise keep your ordinary action. '+PRESSURE_RULES+' '+SWITCH_RULES+MENU_SUFFIX)


def plain_menu(f,tick,usual):
    controls=keys_for(True,True)
    menus=[(usual,'usual '+controls[usual].replace('_',' ')),('c','press their winger with @'),
           ('b','call a teammate to press and keep current run')]
    rot=(tick+f['actor'])%3
    options=menus[rot:]+menus[:rot]
    return (f"Their #{f['carrier']} has a runner #{f['runner']} inside. @ #{f['actor']} is "
            f"{f['own_gap']:.0f} m from the carrier and our #{f['mate']} is {f['mate_gap']:.0f} m away. "
            f"If #{f['mate']} leaves, the nearest other outfielder is {f['inside_cover']:.0f} m from the runner. "
            +' | '.join(f'{k}={v}' for k,v in options))


def main():
    folder=OUT/'unranked-hosted-choices'
    folder.mkdir(exist_ok=True)
    result={}
    cache=cached_player(PARENT)
    try:
        for name,paths in sources().items():
            seen=[]
            for path in paths:
                src=OUT/name/path.name
                wait(src)
                data=read(src)
                if not data:
                    continue
                g=load_match(path)
                for r in data:
                    t=r['tick'];f=r['info'];usual=g['decisions'][t]['reply']
                    seen.append((plain_menu(f,t,usual),usual,r))
            def decide(item):
                text,usual,r=item
                key=cache.choose(text,SYSTEM)
                assert key in (usual,'b','c')
                arm={'b':'teammate','c':'personal'}.get(key,'usual')
                def score(out):
                    return dict(regained=int(out['regain'] is not None),shot=int(out['shot']),delivery=int(out['delivered']),
                                ga=out['ga'],gf=out['gf'])
                return dict(seed=r['seed'],tick=r['tick'],original=usual,reply=key,arm=arm,
                            baseline=score(r['arms']['usual']),selected=score(r['arms'][arm]))
            with ThreadPoolExecutor(5) as pool:
                choices=list(pool.map(decide,seen))
            summary={a:dict(sum((Counter(r[a]) for r in choices),Counter())) for a in ('baseline','selected')}
            summary['actions']=dict(Counter(r['arm'] for r in choices))
            result[name]=summary
            save(folder/(name+'.json'),dict(summary=summary,choices=choices))
            print(name,summary,flush=True)
    finally:
        cache.db.close()
        for s in cache.specialists.values():s.db.close()
    save(folder/'results.json',result)


if __name__=='__main__':
    main()
