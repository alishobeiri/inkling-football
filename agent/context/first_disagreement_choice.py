"""Offer Inkling its two real buttons at the first disagreement between turnover prompts."""
from hard_defense_rl import LABELS

SIMILARITY=('already_behind','within_one_and_half_metres','carrier_inside_twenty_metres',
            'another_defender_nearer','protecting_a_lead','turnover_choice_covers',
            'turnover_choice_closes','turnover_choice_tackles','new_route_farther_from_both')


def history(rows):
    return [dict(conditions=r['conditions'],prior=r['prior'],selected=r['selected'])
            for r in rows if r['tick'] is not None]


def menu(t,s,plain,keys,original,updated,facts,examples):
    assert updated!=original and all(k in keys for k in (updated,original))
    header=plain.split(keys[0]+'=',1)[0]
    a,b=s['score']
    minute=round(90*t/3000)
    intro=(f'Match minute {minute}, score {a}-{b}. This is the first time two defensive instructions '
           'suggest different buttons. Choose your action now and the instruction to use on later '
           'dangerous turnovers this match. '+header)
    labels=[(original,'usual defending'),(updated,'extra turnover review')]
    if t%2:
        labels.reverse()
    options=' | '.join(f"{k}={LABELS[k].replace('_',' ')}, use {name}" for k,name in labels)
    nearest=sorted(examples,key=lambda r:sum(r['conditions'][k]!=facts[k] for k in SIMILARITY))[:8]
    def describe(key):
        scores=[r[key] for r in nearest]
        wins=sum(x>y for x,y in scores)
        clean=sum(x>y==0 for x,y in scores)
        conceded=sum(y for _,y in scores)
        return f'{wins} wins, {clean} clean wins, {conceded} goals conceded'
    evidence=(f'In {len(nearest)} similar hard matches played with both instructions through full time, '
              f'usual defending had {describe("prior")}. Turnover review had {describe("selected")}. ')
    return intro+options,intro+evidence+options
