"""
PSO for a communication problem (NOMA downlink power allocation)
- Implements: base PSO (gBest), inertia weight PSO, constriction-factor PSO, lBest ring topology
- Objective: maximize sum-rate with QoS constraints via penalty
Author: (fill your names)
"""

import numpy as np
import math

def project_power(p: np.ndarray, P: float) -> np.ndarray:
    """Project any vector to feasible power allocation: p_i in [0,P], sum p_i = P."""
    p = np.clip(p, 0.0, P)
    s = float(np.sum(p))
    if s <= 1e-12:
        r = np.random.rand(len(p))
        return P * r / float(np.sum(r))
    return P * p / s

def noma_rates(p: np.ndarray, h: np.ndarray, N0: float) -> np.ndarray:
    """
    NOMA downlink rates for users sorted by channel gain ascending.
    SINR_i = h_i p_i / (h_i * sum_{j>i} p_j + N0)
    """
    p = np.asarray(p, dtype=float)
    rates = []
    for i in range(len(p)):
        interference = float(np.sum(p[i+1:]))
        sinr = h[i] * p[i] / (h[i] * interference + N0)
        rates.append(math.log2(1.0 + sinr))
    return np.array(rates, dtype=float)

def make_objective(P=1.0, h=(0.5,1.0,2.0), N0=1e-3, Rmin=(1.0,1.0,1.0), penalty=50.0):
    h = np.array(h, dtype=float)
    Rmin = np.array(Rmin, dtype=float)

    def obj(x: np.ndarray) -> float:
        p = project_power(x, P)
        rates = noma_rates(p, h, N0)
        sum_rate = float(np.sum(rates))
        viol = np.maximum(0.0, Rmin - rates)
        return sum_rate - penalty * float(np.sum(viol))
    return obj

def pso_optimize(obj_func, dim, bounds, n_particles=40, iters=150,
                 w=0.7, c1=1.5, c2=1.5, variant="base", seed=0, lbest_k=2):
    rng = np.random.default_rng(seed)

    low = np.array([b[0] for b in bounds], dtype=float)
    high = np.array([b[1] for b in bounds], dtype=float)

    X = rng.uniform(low, high, size=(n_particles, dim))
    V = rng.uniform(-np.abs(high-low), np.abs(high-low), size=(n_particles, dim)) * 0.1

    pbest = X.copy()
    pbest_val = np.array([obj_func(x) for x in X], dtype=float)

    gbest_idx = int(np.argmax(pbest_val))
    gbest = pbest[gbest_idx].copy()
    gbest_val = float(pbest_val[gbest_idx])

    # constriction factor settings
    if variant == "constriction":
        c1 = c2 = 2.05
        phi = c1 + c2
        chi = 2.0 / abs(2.0 - phi - math.sqrt(phi*phi - 4.0*phi))
    else:
        chi = 1.0

    hist = []

    for t in range(iters):
        # inertia schedule
        if variant == "inertia":
            w_t = 0.9 - (0.9 - 0.4) * (t / iters)
        else:
            w_t = w

        for i in range(n_particles):
            r1 = rng.random(dim)
            r2 = rng.random(dim)

            # neighborhood best for lBest ring
            if variant == "lbest":
                idxs = [(i + j) % n_particles for j in range(-lbest_k, lbest_k + 1)]
                nb_best = idxs[int(np.argmax(pbest_val[idxs]))]
                social_best = pbest[nb_best]
            else:
                social_best = gbest

            V[i] = chi * (w_t * V[i] + c1 * r1 * (pbest[i] - X[i]) + c2 * r2 * (social_best - X[i]))
            X[i] = X[i] + V[i]
            X[i] = np.clip(X[i], low, high)

            val = float(obj_func(X[i]))
            if val > pbest_val[i]:
                pbest[i] = X[i].copy()
                pbest_val[i] = val

        gbest_idx = int(np.argmax(pbest_val))
        if float(pbest_val[gbest_idx]) > gbest_val:
            gbest_val = float(pbest_val[gbest_idx])
            gbest = pbest[gbest_idx].copy()

        hist.append(gbest_val)

    return gbest, gbest_val, np.array(hist, dtype=float)

if __name__ == "__main__":
    # Problem parameters
    P = 1.0
    h = (0.5, 1.0, 2.0)
    N0 = 1e-3
    Rmin = (1.0, 1.0, 1.0)

    obj = make_objective(P=P, h=h, N0=N0, Rmin=Rmin, penalty=50.0)
    bounds = [(0.0, P)] * 3

    for variant in ["base", "inertia", "constriction", "lbest"]:
        best, best_val, hist = pso_optimize(obj, dim=3, bounds=bounds, variant=variant, seed=0)
        p = project_power(best, P)
        rates = noma_rates(p, np.array(h), N0)
        print(f"Variant={variant:12s} | best objective={best_val:.6f} | p={p} | rates={rates} | sum_rate={np.sum(rates):.6f}")
