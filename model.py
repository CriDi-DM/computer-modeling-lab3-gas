"""2D free flight and local stochastic elastic binary collisions, m = k_B = 1."""
import numpy as np


def reflect(positions, velocities, dt, lower, upper):
    """Exact folding handles any number of wall crossings in one flight."""
    width = np.asarray(upper) - np.asarray(lower)
    if not np.isfinite(dt) or dt < 0 or np.any(width <= 0):
        raise ValueError('Require dt >= 0 and positive box widths')
    phase = np.remainder(positions - lower + velocities * dt, 2 * width)
    positions[:] = lower + np.minimum(phase, 2 * width - phase)
    velocities[:] *= np.where(phase < width, 1, -1)
    # At an exact wall hit the outgoing velocity must point inward.
    velocities[:] = np.where(phase == 0, np.abs(velocities), velocities)
    velocities[:] = np.where(phase == width, -np.abs(velocities), velocities)


def collide(positions, velocities, rng, length=20., cells=4, rate=2., dt=.15):
    """Random disjoint pairs within cells; rotate relative velocity isotropically."""
    if not np.isfinite([length, rate, dt]).all() or length <= 0 or rate < 0 or dt < 0 or not isinstance(cells, int) or cells < 1:
        raise ValueError('Invalid collision parameters')
    if positions.shape != velocities.shape or positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError('Require matching (N, 2) arrays')
    if not np.isfinite(positions).all() or not np.isfinite(velocities).all() or np.any(positions < 0) or np.any(positions > length):
        raise ValueError('Particles must be finite and inside the box')
    cell = np.minimum((positions / length * cells).astype(int), cells - 1)
    ids = cell[:, 0] + cells * cell[:, 1]
    count = 0
    for key in np.unique(ids):
        idx = rng.permutation(np.flatnonzero(ids == key))
        pairs = idx[:len(idx) // 2 * 2].reshape(-1, 2)
        pairs = pairs[rng.random(len(pairs)) < -np.expm1(-rate * dt)]
        a, b = pairs[:, 0], pairs[:, 1]
        center = (velocities[a] + velocities[b]) / 2
        speed = np.linalg.norm(velocities[a] - velocities[b], axis=1) / 2
        angle = rng.uniform(0, 2 * np.pi, len(pairs))
        relative = speed[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
        velocities[a], velocities[b] = center + relative, center - relative
        count += len(pairs)
    return count


def maxwell_pdf(speed, temperature):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Temperature must be positive')
    speed = np.asarray(speed)
    return np.where(speed >= 0, speed / temperature * np.exp(-speed**2 / (2 * temperature)), 0.)


def energy(velocities):
    return float(.5 * np.sum(velocities**2))
