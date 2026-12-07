"""Estimate whether a named opponent receives the ball before a teammate can intercept it."""
from math import dist, exp, hypot, log

from lead_reception import ahead
from short_pass_projection import projected
from shot_preparation import metres


def inputs(state, forecast):
    runner = forecast["index"] - 11
    eta = forecast["eta"]
    ball = metres(state["ball"])
    velocity = metres(state["ball_direction"])
    ours = [n for n, on in enumerate(state["ours_active"]) if on]
    features = [log(forecast["probability"]/max(.001, 1-forecast["probability"])),
                eta, hypot(*velocity), state["ball"][2], state["ball_direction"][2],
                abs(ball[1]), ball[0], abs(forecast["target"][1])]
    # Sample the race at early, middle and late points. Include the keeper in the race.
    for fraction in (.25, .60, 1.):
        t = eta*fraction
        point = ahead(ball, velocity, (1-.978**t)/.022)
        rival_gap = dist(projected(state, "theirs", runner, min(t, 4)), point)
        nearby = sorted(dist(projected(state, "ours", j, min(t, 4)), point) for j in ours)
        features.extend([rival_gap, nearby[0]-rival_gap, nearby[1]-rival_gap])
    return features


def estimate(values, model):
    logit = model["intercept"] + sum(w * max(-4., min(4., (x-m)/scale)) for x, m, scale, w
                                     in zip(values, model["mean"], model["scale"], model["weights"], strict=True))
    return 1/(1+exp(-max(-35., min(35., logit))))
