"""Estimate the benefit of changing the covering defender's next button from paired replays."""
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT

SYSTEM = ('@ is the covering defender. Compare the ordinary button with the movement favored by '
          'past hard-match replays of similar positions. Account for the teammate already challenging '
          'and who protects our goal. Choose one button.' + MENU_SUFFIX)


def features(tag, score):
    return [
        float(tag['side'] == -1), float(tag['source'] == 'deflection'),
        (tag['distance'] - tag['challenger_gap']) / 10,
        tag['rival_gap'] / 4, tag['cover_gap'] / 12, tag['behind'] / 3,
        tag['depth'] / 55, abs(tag['target'][1]) / 30,
        UNIT.get(tag['original'], (0, 0))[0], float(score[1] == 0),
    ]


def estimates(tag, score, model):
    data = features(tag, score)
    values = {}
    for role, head in model['heads'].items():
        if tag[role] == tag['original']:
            continue
        z = [max(-3., min(3., (x-m)/s)) for x,m,s in zip(data, head['mean'], head['scale'], strict=True)]
        values[role] = head['bias'] + sum(a*b for a,b in zip(z, head['weights'], strict=True))
    return values


def recommended(tag, score, model):
    values = estimates(tag, score, model)
    if values:
        role = max(values, key=values.get)
        if values[role] >= model['threshold']:
            return role, values[role]
