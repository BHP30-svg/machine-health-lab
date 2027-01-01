"""One independent snapshot per synthetic machine, one future outcome."""
from math import exp, fsum
from random import Random
from statistics import mean, pstdev

SENSORS = [
    ("Bearing temperature", "°C", 35, 105, 68),
    ("Vibration RMS", "mm/s", 0, 12, 4),
    ("Motor load", "%", 20, 100, 65),
    ("Hours since service", "h", 0, 4000, 1500),
]


def sigmoid(z):
    return 1 / (1 + exp(-z)) if z >= 0 else exp(z) / (1 + exp(z))


def simulate(n=2000, seed=42):
    rng = Random(seed)
    rows = []
    for machine in range(n):
        temperature, vibration, load, hours = x = tuple(
            rng.randint(lo, hi) for _, _, lo, hi, _ in SENSORS
        )
        # Unmeasured wear and random events make the outcome uncertain.
        logit = (-3.2 + .045 * (temperature - 70) + .32 * (vibration - 6)
                 + .016 * (load - 60) + .0005 * (hours - 2000)
                 + 1.2 * (temperature > 85 and vibration >= 8)
                 + rng.gauss(0, .7))
        rows.append((machine, x, int(rng.random() < sigmoid(logit))))
    rng.shuffle(rows)
    return rows


def split(rows):
    cut = len(rows) * 4 // 5
    return rows[:cut], rows[cut:]


def transform(x, centers, scales):
    return [1.] + [(a - b) / c for a, b, c in zip(x, centers, scales, strict=True)]


def fit(train, epochs=120):
    columns = list(zip(*(x for _, x, _ in train)))
    centers = list(map(mean, columns))
    scales = [pstdev(c) or 1 for c in columns]
    samples = [(transform(x, centers, scales), y) for _, x, y in train]
    weights = [0.] * (len(columns) + 1)
    # Full-batch gradient descent on binary cross-entropy.
    for _ in range(epochs):
        gradient = [0.] * len(weights)
        for vector, y in samples:
            error = sigmoid(sum(a*b for a, b in zip(weights, vector))) - y
            for i, value in enumerate(vector):
                gradient[i] += error * value
        weights = [w - .8 * g / len(samples) for w, g in zip(weights, gradient)]
    return dict(centers=centers, scales=scales, weights=weights)


def predict(model, x):
    vector = transform(x, model["centers"], model["scales"])
    return sigmoid(fsum(a*b for a, b in zip(model["weights"], vector)))


def metrics(pairs, threshold=.3):
    tp = sum(p >= threshold and y == 1 for p, y in pairs)
    fp = sum(p >= threshold and y == 0 for p, y in pairs)
    fn = sum(p < threshold and y == 1 for p, y in pairs)
    return dict(brier=mean((p-y)**2 for p, y in pairs),
                precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                tp=tp, fp=fp, fn=fn, tn=len(pairs)-tp-fp-fn)


def experiment():
    train, test = split(simulate())
    model = fit(train)
    rate = mean(y for _, _, y in train)
    pairs = [(predict(model, x), y) for _, x, y in test]
    return dict(model=dict(model, rate=rate), sensors=SENSORS, train=len(train), pairs=pairs,
                baseline=metrics([(rate, y) for _, y in pairs]),
                logistic=metrics(pairs))
