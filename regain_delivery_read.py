"""Describe what a ground pass button actually delivered in comparable native replays."""
from player_context import KEY_TO_ACTION
from regain_pass_or_carry import context
from sampling_protocol import MENU_SUFFIX


SYSTEM=('You control @ and attack right. Compare a carry with asking for a ground pass. '
        'The game chooses the receiver. Use the measured chance of what happens after the button, '
        'the position of our support, and the danger of losing possession. Choose one button.'
        +MENU_SUFFIX)
OUTCOMES=('no_kick','named_teammate','other_teammate','opponent','unknown_first_touch')


def probabilities(tag,model):
    """Shrink a small pass-type/pressure group back toward all passes of that type."""
    k=tag['passing'];band='higher' if tag['kick_chance']>=.5 else 'lower'
    def posterior(counts,prior,weight):
        total=sum(counts.values())+weight
        return {o:(counts.get(o,0)+weight*prior[o])/total for o in OUTCOMES}
    uniform={o:1/len(OUTCOMES) for o in OUTCOMES}
    pooled=posterior(model['all'],uniform,2.5)
    by_type=posterior(model['type'].get(k,{}),pooled,12)
    return posterior(model['group'].get(k+'/'+band,{}),by_type,12)


def message(tag,model):
    text=context(tag);p=tag['passing'];qs=probabilities(tag,model)
    intro,options=text.split(tag['options'][0]+'=',1)
    labels=dict(part.split('=',1) for part in (tag['options'][0]+'='+options).split(' | '))
    labels[p]=(f"{KEY_TO_ACTION[p].replace('_',' ')}. Possible outlet #{tag['receiver']} is onside, "
               f"{tag['pass_gain']:+.0f} m upfield with {tag['receiving_space']:.1f} m of space "
               f"and a rival {tag['lane']:.1f} m from the lane. In similar requests, "
               f"{qs['no_kick']:.0%} produced no prompt kick. The next touch after a kick went to "
               f"#{tag['receiver']} on {qs['named_teammate']:.0%} of all requests, another teammate on "
               f"{qs['other_teammate']:.0%}, and an opponent on {qs['opponent']:.0%}.")
    return intro+' | '.join(k+'='+labels[k] for k in tag['options'])
