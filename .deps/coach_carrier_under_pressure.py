"""Let the two coaches review actual first-touch alternatives from the training fixtures."""
from collections import Counter
import json

from audit_contested_first_touches import sources
from carrier_under_pressure import SYSTEM
from match_store import load_match, save
from play_crowded_warning import read
from probe_carry_after_reception import OUT
from qualify_inkling import ROOT
from sampling_protocol import MENU_SUFFIX

FOLDER = OUT/'coaching'


def main():
    from dotenv import load_dotenv
    from football_loop import coach
    load_dotenv(ROOT/'.env')
    FOLDER.mkdir(exist_ok=True)
    response=FOLDER/'fable.txt'
    if not response.exists():
        examples=[]
        counts=Counter()
        paths=sources()['screen'][:20]
        for p in paths:
            for r in read(OUT/p.name):
                usual=r['arms'][r['usual']]
                counts.update(positions=1,losses=usual['lost'],teammate=usual['teammate'],
                              advanced=usual['advanced'],goals_against=usual['ga'])
                better=[k for k,a in r['arms'].items() if usual['lost'] and not a['lost'] and a['retained']]
                worse=[k for k,a in r['arms'].items() if not usual['lost'] and a['lost']]
                if len(examples)<10 and (better or worse):
                    examples.append(dict(situation=r['info'],usual=r['usual'],usual_result=usual,
                                         held_possession_instead=better,lost_instead=worse))
        evidence=dict(training_games=len(paths),totals=counts,examples=examples)
        save(FOLDER/'development-evidence.json',evidence)
        instruction=('Write one tactical paragraph of at most 55 words for a close challenge after the carrier has '
                     'already controlled the ball for several ticks in our own half. The screen shows the usual '
                     'action and one alternative, who is closing, held aim and sprint, and differences in estimated '
                     'three-second chances of losing possession, reaching a teammate, and advancing. Positive '
                     'loss difference is bad. Prefer useful progression when the ball is safe, protect the clean sheet '
                     'when the challenge is real. Both choices remain selectable. Avoid extra buttons, invented thresholds, '
                     'guarantees, and editorial remarks. The figures come from changing a single button and replaying '
                     'the same later commands; Inkling will react for itself in games. '+json.dumps(evidence))
        reply=coach([load_match(p) for p in paths[:2]],FOLDER,instruction)
        response.write_text(reply.strip()+'\n')
    paragraphs=response.read_text().strip().split('\n\n')
    relevant=[p for p in paragraphs if 'loss' in p.lower() and 'alternative' in p.lower()]
    tactical, = relevant if relevant else paragraphs
    (FOLDER/'system.txt').write_text(SYSTEM.removesuffix(MENU_SUFFIX)+' '+tactical+MENU_SUFFIX)
    print(tactical,flush=True)


if __name__=='__main__':
    main()
