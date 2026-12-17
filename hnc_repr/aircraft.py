"""A toy cruise simulator with a hidden four-way cruise setting.

This is a plausible stand-in for aircraft cruise sensor data, built to test
HNC on a question of the shape Matt asked about; it is not a validated
performance model. A narrowbody twinjet (A320 class) flies cruise segments.
Each flight has a hidden cruise setting ``k`` in {0, 1, 2, 3}, four points
evenly spaced in Mach along the speed / efficiency curve:

* ``k = 0``: maximum-range Mach ``M_MR`` (the Mach that maximises specific
  range, TAS per fuel flow, at the current weight, altitude and temperature),
* ``k = 3``: a high-speed Mach ``M_HS`` where specific range has fallen to
  ``HS_FRACTION`` of its maximum on the fast side (capped at ``M_CAP``),
* ``k = 1, 2``: one and two thirds of the way from ``M_MR`` to ``M_HS``.

The target Mach therefore moves with weight, altitude and temperature, so the
setting is not a fixed speed; it is the position on the curve.

Physics (simplified, standard textbook forms):

* ISA atmosphere with a per-flight temperature deviation ``dT``.
* Lift = weight: ``CL = W g / (0.7 p S M^2)``.
* Drag polar ``CD = CD0 + K CL^2`` plus a Korn-style wave drag
  ``20 (M - Mcrit)^4`` above ``Mcrit = 0.82 - 0.10 CL``.
* Thrust level = thrust / maximum cruise thrust, with a pressure lapse, a
  Mach lapse and a hot-day loss above ISA + 10.
* Fuel flow = TSFC * thrust, TSFC growing with Mach and sqrt(theta), times a
  per-tail engine deterioration factor (a hidden nuisance).

Noise: the autothrottle holds Mach to about +-0.004; thrust has a per-row
transient (accelerations, vertical speed, turbulence) of about 2 % that fuel
flow follows; sensors add their own noise (TAS 0.7 m/s, fuel flow 1 %,
thrust level 0.3 points, gross weight 0.8 %, temperature 0.5 K, altitude 15 ft).

Columns (in this order): ``temperature`` (static air temperature, K),
``altitude`` (ft), ``gross_weight`` (kg), ``thrust_level`` (percent of maximum
cruise thrust), ``tas`` (m/s), ``fuel_flow`` (kg/h). Rows are grouped into
flights (``flight``) and ordered in time (``time``), which lets labels be
taken at evenly spaced times and test rows come from unseen flights.
"""
import numpy as np

COLUMNS = ('temperature', 'altitude', 'gross_weight', 'thrust_level', 'tas', 'fuel_flow')
CONDITIONS = ('temperature', 'altitude', 'gross_weight', 'thrust_level')
TARGETS = ('tas', 'fuel_flow')
SETTINGS = ('max_range', 'econ_low', 'econ_high', 'high_speed')
SETTING_PRIOR = (0.2, 0.35, 0.3, 0.15)

G, R, GAMMA = 9.80665, 287.05, 1.4
S_WING = 122.6                 # m^2
CD0, K_INDUCED = 0.0245, 0.0375
T_MAX_SL = 2 * 118e3           # N, two engines (static sea level, used through the lapse)
TSFC0 = 1.55e-5                # kg / (N s) at M 0.78, ISA tropopause
HS_FRACTION = 0.93
M_CAP = 0.83
M_GRID = np.linspace(0.60, 0.86, 261)


def atmosphere(alt_ft, dt):
    """Static temperature (K) and pressure (Pa) of ISA + ``dt``."""
    h = np.asarray(alt_ft) * 0.3048
    t_isa = np.where(h < 11000, 288.15 - 0.0065 * h, 216.65)
    p = np.where(h < 11000, 101325 * (1 - 2.25577e-5 * h) ** 5.25588,
                 22632.06 * np.exp(-(h - 11000) / 6341.62))
    return t_isa + dt, p


def drag(mach, weight, p):
    """Drag (N) of the clean cruise configuration."""
    q_s = 0.7 * p * S_WING * mach ** 2
    cl = weight * G / q_s
    mcrit = 0.82 - 0.10 * cl
    wave = 20.0 * np.clip(mach - mcrit, 0, None) ** 4
    return q_s * (CD0 + K_INDUCED * cl ** 2 + wave)


def max_thrust(mach, p, temp, dt):
    """Maximum cruise thrust (N)."""
    lapse = (p / 101325) ** 0.85 * (1 - 0.30 * mach)
    hot = 1 - 0.012 * np.clip(dt - 10, 0, None)
    return 1.05 * T_MAX_SL * lapse * hot


def tsfc(mach, temp):
    return TSFC0 * (1 + 0.45 * (mach - 0.78)) * np.sqrt(temp / 216.65)


def specific_range(mach, weight, p, temp):
    """Metres per kg of fuel (higher is better), nominal engines."""
    a = np.sqrt(GAMMA * R * temp)
    return mach * a / (tsfc(mach, temp) * drag(mach, weight, p))


def target_mach(weight, p, temp):
    """``(M_MR, M_HS)`` per row, from a Mach grid search."""
    m = M_GRID[None, :]
    sr = specific_range(m, weight[:, None], p[:, None], temp[:, None])
    i = sr.argmax(1)
    m_mr = M_GRID[i]
    best = sr[np.arange(len(i)), i]
    fast = (m >= m_mr[:, None]) & (sr <= HS_FRACTION * best[:, None])
    j = np.where(fast.any(1), fast.argmax(1), len(M_GRID) - 1)
    m_hs = np.minimum(M_GRID[j], M_CAP)
    m_hs = np.maximum(m_hs, m_mr + 0.02)
    return m_mr, m_hs


def simulate(n_flights, seed, rows_per_flight=30, tails=20):
    """Simulate ``n_flights`` cruise segments; returns a dict of arrays.

    Keys: ``x`` (rows x 6, physical units, ``COLUMNS`` order), ``setting``,
    ``flight``, ``time`` (global time order), ``tail``, ``mach``, ``m_mr``,
    ``m_hs`` and ``position`` (true position along the curve, 0 = max range,
    1 = high speed).
    """
    rng = np.random.default_rng(seed)
    deterioration = 1 + rng.uniform(0.0, 0.05, size=tails)
    rows = []
    for f in range(n_flights):
        tail = rng.integers(tails)
        k = rng.choice(4, p=SETTING_PRIOR)
        w = rng.uniform(56e3, 76e3)
        dt = rng.normal(4, 8)
        fl = rng.choice(np.arange(300, 400, 20))
        for r in range(rows_per_flight):
            # Occasional 2,000 ft step climb when light enough.
            if fl < 380 and w < 66e3 - 3e3 * (fl - 300) / 20 and rng.random() < 0.08:
                fl += 20
            rows.append((f, r, tail, k, w, dt + rng.normal(0, 0.8), fl * 100.0))
            w -= rng.uniform(180, 260)          # ~5 min of cruise fuel burn
    f, r, tail, k, w, dt, alt = map(np.asarray, zip(*rows))
    alt = alt + rng.normal(0, 40, size=len(alt))          # level-off / altitude hold
    temp, p = atmosphere(alt, dt)
    m_mr, m_hs = target_mach(w, p, temp)
    mach = m_mr + k / 3 * (m_hs - m_mr) + rng.normal(0, 0.004, size=len(w))
    d = drag(mach, w, p)
    thrust = d * (1 + rng.normal(0, 0.02, size=len(w)))
    tas = mach * np.sqrt(GAMMA * R * temp)
    ff = tsfc(mach, temp) * thrust * deterioration[tail] * 3600
    level = 100 * thrust / max_thrust(mach, p, temp, dt)
    n = len(w)
    x = np.column_stack([
        temp + rng.normal(0, 0.5, n),
        alt + rng.normal(0, 15, n),
        w * (1 + rng.normal(0, 0.008, n)),
        level + rng.normal(0, 0.3, n),
        tas + rng.normal(0, 0.7, n),
        ff * (1 + rng.normal(0, 0.01, n)),
    ])
    # Flights interleave in time (many aircraft); order rows by a global clock.
    start = rng.uniform(0, n_flights, size=n_flights)
    time = start[f] + r * 5 / (60 * 24)
    return {'x': x.astype(np.float64), 'setting': k.astype(int), 'flight': f.astype(int),
            'time': time, 'tail': tail.astype(int), 'mach': mach, 'm_mr': m_mr, 'm_hs': m_hs,
            'position': (mach - m_mr) / (m_hs - m_mr)}


def evenly_spaced(time, n, phase=0.0):
    """Indices of ``n`` rows at evenly spaced times (nearest row in time order)."""
    order = np.argsort(time)
    pos = ((np.arange(n) + phase) * len(order) / n).astype(int)
    return order[np.clip(pos, 0, len(order) - 1)]
