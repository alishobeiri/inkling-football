"""Show comparable short-term possession risks for the pass and the carrying option."""
from math import exp

from first_touch_danger import log_odds
from regain_action_value import features
from regain_pass_or_carry import context
from sampling_protocol import MENU_SUFFIX

SYSTEM = ('You control @ in our half, attacking right. Compare the two options. Use the five-second '
          'outcomes from similar pressured regains to protect possession and create a route upfield. '
          'Choose one button for the best match result.' + MENU_SUFFIX)
OUTCOMES = ('own_half_loss','outlet','advanced')


def outlook(rows,t,tag,model):
    xs,_=features(rows,t,tag,model)
    return {k:{event:1/(1+exp(-log_odds(x,head))) for event,head in model['heads'].items()} for k,x in xs.items()}


def message(tag,estimates):
    plain=context(tag)
    first=tag['options'][0]+'='
    intro,menu=plain.split(first,1)
    labels=(first+menu).split(' | ')
    for i,k in enumerate(tag['options']):
        assert labels[i].startswith(k+'=')
        q=estimates[k]
        labels[i]+=(f". In 5 s: own-half loss {q['own_half_loss']:.0%}, teammate controls "
                    f"{q['outlet']:.0%}, advance at least 8 m {q['advanced']:.0%}")
    return intro+' | '.join(labels)
