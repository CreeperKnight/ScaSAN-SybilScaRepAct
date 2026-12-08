"""Controlled raw/aggregate walks. Activity IDs always refer to real event groups."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy import sparse

from scasan.algorithms import _row_normalize
from scasan.graph import ActivityGraph


def totals(matrix, axis=1):
    return np.asarray(matrix.sum(axis=axis)).ravel()


def incidence(rows, cols, values, shape):
    return sparse.csr_matrix((values, (rows, cols)), shape=shape)


def row_scale(matrix, weights):
    return matrix.multiply(weights[:, None]).tocsr()


@dataclass
class Representation:
    graph: ActivityGraph
    ownership: np.ndarray
    raw_to_group: np.ndarray | None = None
    likes: sparse.csr_matrix | None = None  # user -> represented activity


def represent(raw, aggregate=False):
    if not aggregate:
        return Representation(raw, np.ones(raw.n_activities))
    group, mapping, count = np.unique(raw.kinds.astype(np.int64) * raw.n_users + raw.creators,
                                      return_inverse=True, return_counts=True)
    project = incidence(mapping, np.arange(mapping.size), np.ones(mapping.size), (group.size, mapping.size))
    graph = ActivityGraph(raw.user_ids, raw.friendship, group % raw.n_users, group // raw.n_users,
                          project @ raw.mentions, project @ raw.follows @ project.T, raw.n_honest)
    return Representation(graph, count.astype(float), mapping)


class Walk:
    def __init__(self, rep, seeds):
        g = rep.graph
        seeds = np.unique(np.asarray(seeds, dtype=np.int64))
        if not seeds.size or seeds.min() < 0 or seeds.max() >= g.n_users:
            raise ValueError("invalid seed set")
        self.n = g.n_users
        self.owner = g.creators
        self.seed = np.zeros(self.n)
        self.seed[seeds] = 1 / seeds.size
        self.trusted = np.flatnonzero(self.seed[self.owner])
        if not self.trusted.size:
            raise ValueError("no seed activities")
        self.friend = _row_normalize(g.friendship)
        self.degree = totals(g.friendship)
        if np.any(self.degree <= 0):
            raise ValueError("the controlled protocol requires positive friendship degree")
        self.virtual_edges = 0

    def initial(self):
        return np.r_[self.seed, np.zeros(self.owner.size)]


class SAN(Walk):
    """Algorithms 1–5 of Zhang et al. Unit virtual edges are applied as rank-one terms."""
    def __init__(self, rep, seeds, *, virtual="none", weighted=False, k=0, activity_steps=1, jump=.15):
        super().__init__(rep, seeds)
        if virtual not in {"none", "vua", "vau"} or k < 0 or activity_steps < 1 or not 0 <= jump <= 1:
            raise ValueError("invalid SAN parameters")
        g = rep.graph
        self.virtual, self.k, self.steps, self.jump = virtual, k, activity_steps, jump
        self.seeds = np.flatnonzero(self.seed)
        self.friend = _row_normalize(g.friendship if weighted else (g.friendship > 0))
        follow = g.follows if weighted else (g.follows > 0).astype(float)
        mention = g.mentions if weighted else (g.mentions > 0).astype(float)
        weight = rep.ownership if weighted else np.ones(g.n_activities)
        self.follow = _row_normalize(follow)
        self.teleport = np.where(np.diff(follow.indptr) > 0, jump, 1.)
        count = np.bincount(self.owner, weights=weight, minlength=self.n)
        self.inactive = np.flatnonzero(count == 0)
        self.create_prob = weight / count[self.owner]
        self.no_mention = np.flatnonzero(np.diff(mention.indptr) == 0)
        activity_degree = weight + totals(mention)
        degree = totals(g.friendship if weighted else g.friendship > 0)
        coupling = .05 * .9 ** np.log2(degree)
        self.divisor = degree + totals(mention, 0) + np.bincount(
            self.owner, weights=totals(follow, 0), minlength=self.n)
        if virtual == "vua":
            self.virtual_edges = self.inactive.size * self.trusted.size
            activity_degree[self.trusted] += self.inactive.size
            self.divisor[self.inactive] += totals(follow, 0)[self.trusted].sum()
        else:
            coupling[self.inactive] = 1.
        if virtual == "vau":
            self.virtual_edges = self.no_mention.size * self.seeds.size
            activity_degree[self.no_mention] += self.seeds.size
            self.divisor[self.seeds] += self.no_mention.size
        self.layer = np.r_[coupling, np.full(g.n_activities, .5)]
        self.inverse = 1 / activity_degree
        self.owner_prob = weight * self.inverse
        self.mention = row_scale(mention, self.inverse)

    def cross(self, users, acts):
        new_users = np.bincount(self.owner, weights=acts * self.owner_prob, minlength=self.n) + acts @ self.mention
        new_acts = users[self.owner] * self.create_prob
        if self.virtual == "vua":
            new_acts[self.trusted] += users[self.inactive].sum() / self.trusted.size
            new_users[self.inactive] += acts[self.trusted] @ self.inverse[self.trusted]
        else:
            new_users[self.inactive] += users[self.inactive]
        if self.virtual == "vau":
            new_users[self.seeds] += acts[self.no_mention] @ self.inverse[self.no_mention]
        return new_users, new_acts

    def step(self, state):
        same = self.layer * state
        us, acts = same[:self.n], same[self.n:]
        same_users = (1 - self.jump) * (us @ self.friend) + self.jump * us.sum() * self.seed
        for _ in range(self.steps):
            mass = acts @ self.teleport
            acts = (1 - self.jump) * (acts @ self.follow)
            acts[self.trusted] += mass / self.trusted.size
        other = state - same
        cross_users, cross_acts = other[:self.n], other[self.n:]
        for _ in range(2 * self.k + 1):
            cross_users, cross_acts = self.cross(cross_users, cross_acts)
        return np.r_[same_users + cross_users, acts + cross_acts]


class SRA(Walk):
    """The same SRA rule on event nodes or counted (owner, kind) groups."""
    def __init__(self, rep, seeds, *, alpha=.1, beta=.04, gamma=.425, lambda1=2., lambda2=3.,
                 component="all"):
        super().__init__(rep, seeds)
        if min(alpha,beta,gamma) < 0 or max(alpha+beta,alpha+gamma) >= 1 or min(lambda1,lambda2)<=0:
            raise ValueError("invalid SRA parameters")
        g = rep.graph
        self.beta, self.ua, self.aa = beta, alpha, alpha
        if component in {"no_user_restart","no_restart"}:
            self.beta /= 1-alpha
            self.ua = 0.
        if component in {"no_activity_restart","no_restart"}:
            gamma /= 1-alpha
            self.aa = 0.
        if component == "equal_weights":
            lambda1 = lambda2 = 1.
        self.fallback_self = component == "self_fallback"
        self.divisor = np.ones(self.n) if component == "no_degree_norm" else self.degree
        self.gamma = gamma * g.kinds
        if component == "no_source":
            self.gamma = np.zeros_like(self.gamma)
        weight = rep.ownership
        creation = weight * np.where(g.kinds, lambda1, lambda2)
        total = np.bincount(self.owner, weights=creation, minlength=self.n)
        self.likes = None
        if rep.likes is not None and component != "no_likes":
            total += totals(rep.likes)
            self.likes = row_scale(rep.likes, 1 / np.maximum(total, 1))
        self.create_prob = creation / total[self.owner]
        self.inactive = np.flatnonzero(total == 0)
        mentions = g.mentions if component != "no_mention" else sparse.csr_matrix(g.mentions.shape)
        denominator = weight + totals(mentions)
        return_mass = 1 - self.aa - self.gamma
        self.owner_prob = return_mass * weight / denominator
        self.mention = row_scale(mentions, return_mass / denominator)
        self.follow = row_scale(_row_normalize(g.follows), self.gamma)
        self.dangling = self.gamma * (np.diff(g.follows.indptr) == 0)

    def step(self, state):
        users, acts = state[:self.n], state[self.n:]
        new_users = self.beta * (users @ self.friend) + self.ua * users.sum() * self.seed
        new_users += np.bincount(self.owner, weights=acts * self.owner_prob, minlength=self.n) + acts @ self.mention
        flow = 1 - self.ua - self.beta
        new_acts = flow * users[self.owner] * self.create_prob + acts @ self.follow
        if self.likes is not None:
            new_acts += flow * (users @ self.likes)
        restart = self.aa * acts.sum() + acts @ self.dangling
        if self.fallback_self:
            new_users[self.inactive] += flow * users[self.inactive]
        else:
            restart += flow * users[self.inactive].sum()
        new_acts[self.trusted] += restart / self.trusted.size
        return np.r_[new_users, new_acts]


def iterate(op, epsilon=.001, maximum=100000, norm=2):
    if not 0 < epsilon or maximum < 1 or norm not in (1, 2):
        raise ValueError("invalid stopping criterion")
    state = op.initial()
    trace = []
    start = perf_counter()
    for iteration in range(1, maximum + 1):
        updated = op.step(state)
        residual = float(np.linalg.norm(updated-state, ord=norm))
        if not np.isfinite(residual):
            raise FloatingPointError("non-finite residual")
        trace.append((iteration,residual,perf_counter()-start))
        state = updated
        if residual <= epsilon:
            break
    return state, trace

