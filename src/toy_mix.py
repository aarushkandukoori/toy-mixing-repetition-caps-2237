"""Toy illustration on synthetic data: a data mixing loss model with finite domains.

Inspired by Chen et al., Olmix: A Framework for Data Mixing Throughout LM
Development (arXiv:2602.12237).

Every number here (domain sizes, task relevance, exponents, the repetition
decay constant) is this toy's own choice. Nothing is fit to real training runs.

Model:
  * A mix w (on the simplex) and a budget T give w_d * T tokens from domain d.
  * Domain d has avail_d unique tokens. Past one epoch, extra tokens are worth
    less, following the form used by Muennighoff et al. (arXiv:2305.16264)
    with a toy decay constant R_DECAY.
  * Task k has score s_k = sum_d rel_kd * ((eff_d + EPS)^BETA - EPS^BETA) and
    loss 1 + s_k^(-ALPHA). The mix loss is the mean over tasks.
  * With aware=False the repetition penalty is ignored (eff_d = w_d * T).
    This is the view a planner gets from small runs that never repeat data.

The true loss is convex in w, so projected gradient descent finds the optimum.

Pure Python standard library (math, random): no third-party dependency, and
every operation runs in a fixed order, so results are bit-for-bit repeatable.
"""
import math
import random

DOMAINS = ["web", "code", "math", "papers", "qa"]
# Unique tokens per domain (toy units). Web is large enough never to bind.
BASE_AVAIL = (5000.0, 120.0, 8.0, 30.0, 3.0)
# Relevance of each domain (columns) to three synthetic tasks (rows).
BASE_REL = (
    (1.0, 0.1, 0.1, 0.5, 0.3),  # general task
    (0.2, 1.0, 0.3, 0.1, 0.1),  # code task
    (0.2, 0.3, 1.0, 0.4, 0.8),  # reasoning task
)
ALPHA = 0.5        # power-law exponent of each task loss
BETA = 0.5         # diminishing returns within a domain
EPS = 0.01         # keeps gradients finite at zero weight
R_DECAY = 5.0      # toy repetition decay constant (in epochs)
IRREDUCIBLE = 1.0  # loss floor of every task
_EPS_POW = EPS ** BETA


def base_world():
    """Return the hand-set synthetic world used for the main figure."""
    return {"avail": list(BASE_AVAIL), "rel": [list(row) for row in BASE_REL]}


def jittered_world(seed, sigma=0.3):
    """Return a randomly perturbed synthetic world (fixed seed).

    Sizes of the four non-web domains and all relevance values are multiplied
    by independent log-normal factors.
    """
    rng = random.Random(seed)
    world = base_world()
    for d in range(1, len(DOMAINS)):
        world["avail"][d] *= math.exp(sigma * rng.gauss(0.0, 1.0))
    for row in world["rel"]:
        for d in range(len(row)):
            row[d] *= math.exp(sigma * rng.gauss(0.0, 1.0))
    return world


def epochs(w, budget, world):
    """Passes over each domain's unique data implied by mix w at this budget."""
    return [wd * budget / a for wd, a in zip(w, world["avail"])]


def max_epochs(w, budget, world):
    """Largest number of passes over any single domain."""
    return max(epochs(w, budget, world))


def effective_tokens(w, budget, world, aware):
    """Tokens per domain after discounting repeats (if aware is True)."""
    eff = []
    for wd, a in zip(w, world["avail"]):
        seen = wd * budget
        if aware and seen > a:
            extra = seen / a - 1.0
            eff.append(a * (1.0 + R_DECAY * (1.0 - math.exp(-extra / R_DECAY))))
        else:
            eff.append(seen)
    return eff


def _scores(eff, world):
    """Per-task score from effective tokens."""
    gains = [(e + EPS) ** BETA - _EPS_POW for e in eff]
    return [sum(r * g for r, g in zip(row, gains)) for row in world["rel"]]


def mix_loss(w, budget, world, aware=True):
    """Mean task loss of mix w. aware=True is the true toy loss."""
    s = _scores(effective_tokens(w, budget, world, aware), world)
    return sum(IRREDUCIBLE + sk ** (-ALPHA) for sk in s) / len(s)


def mix_grad(w, budget, world, aware=True):
    """Analytic gradient of mix_loss with respect to w."""
    eff = effective_tokens(w, budget, world, aware)
    s = _scores(eff, world)
    n = len(s)
    dl_ds = [-ALPHA * sk ** (-ALPHA - 1.0) / n for sk in s]
    grad = []
    for d, (wd, a, e) in enumerate(zip(w, world["avail"], eff)):
        dl_de = sum(c * row[d] for c, row in zip(dl_ds, world["rel"]))
        dl_de *= BETA * (e + EPS) ** (BETA - 1.0)
        if aware:
            extra = max(wd * budget / a - 1.0, 0.0)
            de_dw = budget * math.exp(-extra / R_DECAY)  # equals budget below one epoch
        else:
            de_dw = budget
        grad.append(dl_de * de_dw)
    return grad


def _clipped_sum(v, upper, tau):
    return sum(min(max(x - tau, 0.0), u) for x, u in zip(v, upper))


def project_capped_simplex(v, upper):
    """Euclidean projection of v onto {w : sum w = 1, 0 <= w <= upper}.

    The solution is clip(v - tau, 0, upper). The sum is piecewise linear and
    non-increasing in tau with breakpoints at v and v - upper, so tau is found
    exactly by scanning the sorted breakpoints and interpolating.
    """
    taus = sorted([x - u for x, u in zip(v, upper)] + list(v))
    tau = taus[-1]
    prev_t = prev_g = None
    for t in taus:
        g = _clipped_sum(v, upper, t)
        if g <= 1.0:
            if prev_t is None:
                tau = t
            else:
                tau = prev_t + (prev_g - 1.0) * (t - prev_t) / (prev_g - g)
            break
        prev_t, prev_g = t, g
    return [min(max(x - tau, 0.0), u) for x, u in zip(v, upper)]


def optimize_mix(budget, world, aware, cap_epochs=math.inf, max_iter=1500):
    """Minimize mix_loss over the simplex with at most cap_epochs per domain.

    Projected gradient descent with Armijo backtracking and step growth.
    """
    upper = [min(1.0, cap_epochs * a / budget) for a in world["avail"]]
    if sum(upper) < 1.0:
        raise ValueError("cap too tight: not enough unique data for this budget")
    n = len(upper)
    w = project_capped_simplex([1.0 / n] * n, upper)
    f = mix_loss(w, budget, world, aware)
    step = 1e-3
    for _ in range(max_iter):
        g = mix_grad(w, budget, world, aware)
        while True:
            w_new = project_capped_simplex(
                [x - step * gx for x, gx in zip(w, g)], upper)
            f_new = mix_loss(w_new, budget, world, aware)
            decrease = sum(gx * (x - y) for gx, x, y in zip(g, w, w_new))
            if f_new <= f - 1e-4 * decrease:
                break
            step *= 0.5
            if step < 1e-16:
                return w
        moved = max(abs(y - x) for x, y in zip(w, w_new))
        w, f = w_new, f_new
        if moved < 1e-11:
            break
        step *= 2.0
    return w
