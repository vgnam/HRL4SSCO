"""Experimental tie handling for the user's Prophet code. This module needs only
NumPy and prophet_unlearned.py. It does not inspect the true live-edge draw.
"""
import numpy as np
from prophet_unlearned import sample_scenarios, greedy_cover


def gain_consensus_action(sim, t, M, rng, tau0=.3, rho=.2, medoid=True):
    """Same primary greedy criterion, tie-break with empirical singleton gains.
    Candidate IDs are remapped before the call to the original lazy greedy.
    Bitsets of the covered nodes stay in the original coordinates.
    """
    R = sim.T - t
    k = sim.budget_r
    if not k:
        return []
    avail = [v for v, status in enumerate(sim.status) if status == 0]
    if not avail:
        return []
    reaches, bases = sample_scenarios(sim.inst, sim.status, R, M, rng)

    def profile(v):
        values = [(r[v] & ~base).bit_count() for r, base in zip(reaches, bases)]
        return (sum(values), *values)

    # Python's stable sort retains original ID only for a complete profile tie.
    avail.sort(key=profile, reverse=True)
    votes = np.zeros(len(avail), dtype=int)
    sets = []
    for r, base in zip(reaches, bases):
        order = [r[v] for v in avail]
        chosen, _ = greedy_cover(range(len(avail)), order, base, k)
        votes[chosen] += 1
        sets.append(chosen)
    ranked = sorted(range(len(avail)), key=lambda i: -votes[i])
    if R == 1:
        return [avail[i] for i in ranked[:k]]
    threshold = np.clip(tau0-rho*t/(sim.T-1), 0., 1.)*M - 1e-9
    if medoid:
        distances = [sum(1-2*votes[i]/M for i in chosen) for chosen in sets]
        keep = set(sets[np.argmin(distances)])
    else:
        keep = range(len(avail))
    return [avail[i] for i in ranked if votes[i] >= threshold and i in keep][:k]

