# Author: Mazen Karim Alaaeldin Abdelrahmen | ID: 222200065 | AIE425 Assignment 1 (Track C)
"""User features, z-scores, K-means (random init, Lecture 10), silhouette and elbow, from scratch.

Plain Python only: lists, loops, `math` and the standard `random` module (seeded).
Points are lists of 3 numbers; labels are a list of cluster numbers.
"""
import math
import random


def user_features(train):
    """Per user, from training ratings only: [mean, log(1 + n), population std].

    Returns (user ids, feature rows, rating counts), users in increasing id order.
    """
    ratings = {}
    for user_id, rating in zip(train["user_id"], train["rating"]):
        ratings.setdefault(int(user_id), []).append(float(rating))
    user_ids, rows, counts = [], [], []
    for user_id in sorted(ratings):
        values = ratings[user_id]
        n = len(values)
        mean = sum(values) / n
        std = math.sqrt(sum((r - mean) ** 2 for r in values) / n)     # divide by N
        user_ids.append(user_id)
        rows.append([mean, math.log(1 + n), std])
        counts.append(n)
    return user_ids, rows, counts


def zscore(rows):
    """z = (x - mu) / sigma per feature, mu and sigma over all training users (divide by N)."""
    n, d = len(rows), len(rows[0])
    mu = [sum(row[j] for row in rows) / n for j in range(d)]
    sigma = [math.sqrt(sum((row[j] - mu[j]) ** 2 for row in rows) / n) for j in range(d)]
    z = [[(row[j] - mu[j]) / sigma[j] for j in range(d)] for row in rows]
    return z, mu, sigma


def squared_distance(a, b):
    total = 0.0
    for x, y in zip(a, b):
        total += (x - y) ** 2
    return total


def nearest(point, centers):
    """(index of the nearest center, squared distance to it)."""
    best, best_d = 0, squared_distance(point, centers[0])
    for c in range(1, len(centers)):
        d = squared_distance(point, centers[c])
        if d < best_d:
            best, best_d = c, d
    return best, best_d


def random_centers(points, k, rng):
    """Lecture 10 initialisation: K distinct data points chosen at random as the first centroids."""
    return [list(points[index]) for index in rng.sample(range(len(points)), k)]


def mean_of(points, members, dim):
    return [sum(points[m][j] for m in members) / len(members) for j in range(dim)]


def lloyd(points, centers, max_iter=300):
    """Alternate assignment and center update until the labels stop changing."""
    k, dim = len(centers), len(points[0])
    labels = None
    for iteration in range(1, max_iter + 1):
        assigned = [nearest(p, centers) for p in points]
        new_labels = [a[0] for a in assigned]
        # An empty cluster takes the point that is currently worst represented.
        for c in range(k):
            if c not in new_labels:
                far = max(range(len(points)), key=lambda x: assigned[x][1])
                new_labels[far] = c
        if new_labels == labels:
            break
        labels = new_labels
        members = [[] for _ in range(k)]
        for position, c in enumerate(labels):
            members[c].append(position)
        centers = [mean_of(points, members[c], dim) for c in range(k)]
    wcss = sum(squared_distance(p, centers[c]) for p, c in zip(points, labels))
    return labels, centers, wcss, iteration


def kmeans(points, k, n_init=10, seed=425):
    """Lecture 10: repeat with `n_init` different random initialisations, keep the lowest SSE (WCSS)."""
    rng = random.Random(seed)
    best = None
    for _ in range(n_init):
        run = lloyd(points, random_centers(points, k, rng))
        if best is None or run[2] < best[2]:
            best = run
    return best


def silhouette(points, labels):
    """Mean silhouette over ALL points: s = (b - a) / max(a, b), s = 0 for a singleton.

    a = mean distance to the other members of the own cluster,
    b = smallest mean distance to the members of another cluster.
    Each pair distance is computed once and added to both points' per-cluster sums.
    """
    n, k = len(points), max(labels) + 1
    sizes = [0] * k
    for c in labels:
        sizes[c] += 1
    sums = [[0.0] * k for _ in range(n)]          # sums[i][c] = total distance from i to c
    for i in range(n):
        p, sum_i, label_i = points[i], sums[i], labels[i]
        for j in range(i + 1, n):
            d = math.sqrt(squared_distance(p, points[j]))
            sum_i[labels[j]] += d
            sums[j][label_i] += d
    total = 0.0
    for i in range(n):
        own = labels[i]
        if sizes[own] == 1:
            continue                               # singleton contributes 0
        a = sums[i][own] / (sizes[own] - 1)
        b = min(sums[i][c] / sizes[c] for c in range(k) if c != own)
        total += (b - a) / max(a, b)
    return total / n


def elbow_by_chord(ks, wcss):
    """K whose point is farthest from the straight line (chord) joining the first and last points.

    Both axes are first scaled to [0, 1] so that K and WCSS (very different units) count
    equally. Returns (K_elbow, distance of every point).
    """
    def scale(values):
        low, high = min(values), max(values)
        return [(v - low) / (high - low) for v in values]

    x, y = scale(ks), scale(wcss)
    dx, dy = x[-1] - x[0], y[-1] - y[0]
    length = math.sqrt(dx * dx + dy * dy)
    distances = [abs((xi - x[0]) * dy - (yi - y[0]) * dx) / length for xi, yi in zip(x, y)]
    best = max(range(len(ks)), key=lambda position: distances[position])
    return int(ks[best]), distances
