"""Модель потока данных сепаратора-сливкоотделителя ОСЦП-1.

Те же уравнения и допущения, что в пунктах 3.1-3.3 ноутбука TOBD_kursovaya.ipynb.
"""
import numpy as np
import pandas as pd
from scipy.signal import lfilter

SPEC = dict(Q0=1000.0, n0=8000.0, session_max_min=60, sludge_l=0.6, p_max=0.18,
            fat_in=(3.0, 5.0), t_sep=(40.0, 45.0), ratio=(4, 12), skim_max=0.05)
ASSUME = dict(I0=1500 / (3 ** 0.5 * 380 * 0.8 * 0.8), v0=2.0, n_crit=3000.0, tau_bearing=900,
              S0=0.03, F0=4.0, T0=42.5, Q_work=950.0, visc=0.022,
              k_v=0.6, vib_spread=0.12, wear_amp=6.0)   # влияние вибрации, разброс смен, размах износа


def ar1(rng, n, sigma, tau):
    # Плавные случайные колебания: стационарный процесс AR(1) с постоянной времени tau
    phi = np.exp(-1 / tau)
    noise = rng.normal(0, sigma * np.sqrt(1 - phi ** 2), n)
    noise[0] = rng.normal(0, sigma)
    return lfilter([1], [1, -phi], noise)


def simulate_session(rng, start, fat_day, wear=None, fault=None, force=None):
    """Одна смена с шагом 1 с. force - сила аномалии от 0 до 1; None - случайная от 0.35 до 1."""
    up = int(rng.uniform(180, 300))
    work = int(rng.uniform(45, 53) * 60)
    down = 120
    n = up + work + down
    t = np.arange(n)
    sep = (t >= up) & (t < up + work)
    label = np.full(n, 'normal', dtype=object)

    # Окно и сила короткой аномалии
    drawn = rng.uniform(0.35, 1.0)
    force = drawn if force is None else force
    a = up + int(rng.uniform(0.15, 0.55) * work)
    b = min(a + int(rng.uniform(5, 15) * 60), up + work)
    ramp = np.zeros(n)
    ramp[a:b] = np.minimum(1, np.arange(b - a) / 60) * force     # нарастает за минуту
    on = lambda name: ramp if fault == name else 0.0

    # Режим работы
    rpm = np.where(t < up, SPEC['n0'] * (1 - np.exp(-4 * t / up)) / (1 - np.exp(-4)), SPEC['n0'])
    rpm = np.where(t >= up + work, SPEC['n0'] * np.exp(-(t - up - work) / 90), rpm)
    rpm = rpm * (1 - 0.15 * on('speed_drop'))
    x = rpm / SPEC['n0']
    flow = np.where(sep, ASSUME['Q_work'] + ar1(rng, n, 12, 120), 0) * (1 + 0.3 * on('flow_surge'))
    temp = ASSUME['T0'] + ar1(rng, n, 0.5, 300) - 14 * on('cold_feed')
    fat_in = np.clip(fat_day + rng.normal(0, 0.08) + ar1(rng, n, 0.02, 600), *SPEC['fat_in'])
    parts = rng.uniform(7, 10)                                   # сливки : обрат = 1 : parts
    share = 1 / (1 + parts)

    # Шлам накапливается только при подаче молока
    rate = rng.uniform(0.35, 0.5) / 3600
    fill = np.cumsum(np.where(sep, rate * (1 + (12 * force if fault == 'sludge_overfill' else 0) * (t >= a)), 0))
    fill = np.minimum(fill / SPEC['sludge_l'], 1.0)

    # Вибрация: дисбаланс, прохождение критических оборотов, шлам, неисправности
    wear = np.zeros(n) if wear is None else np.broadcast_to(np.asarray(wear, float), n)
    resonance = 2.5 * np.exp(-((rpm - ASSUME['n_crit']) / 500) ** 2)
    unbalance = 4 * force if fault == 'imbalance' else 0.0
    level = ASSUME['v0'] * np.exp(rng.normal(0, ASSUME['vib_spread']) + ar1(rng, n, 0.05, 400))   # сборка и дрейф
    vib = level * x ** 2 * (0.95 + 0.1 * fill ** 2) + resonance + x ** 2 * (unbalance + ASSUME['wear_amp'] * wear)
    vib = vib + x ** 2 * 1.5 * (np.maximum(fill - 0.8, 0) / 0.2)

    # Качество разделения
    mu = np.exp(-ASSUME['visc'] * (temp - ASSUME['T0']))
    k_v = 1 + ASSUME['k_v'] * np.maximum(vib / ASSUME['v0'] - 1, 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        skim = (ASSUME['S0'] * flow / SPEC['Q0'] / x ** 2 * mu * fat_in / ASSUME['F0']
                * k_v * (1 + 1.5 * fill ** 4))
    skim = np.where(sep, skim, np.nan)
    cream = (fat_in - (1 - share) * skim) / share

    # Ток, температура подшипника, давление
    current = ASSUME['I0'] * (0.45 * x ** 2 + 0.4 * flow / SPEC['Q0'] * x ** 2
                              + 0.03 * np.maximum(vib - ASSUME['v0'], 0))
    current = np.where(t < up, current + ASSUME['I0'] * 0.9 * (1 - x) + 0.3, current)
    current = np.where(t >= up + work, 0, current)
    ambient = 20 + rng.normal(0, 2)
    target = 28 * x + 3.0 * np.maximum(vib - ASSUME['v0'], 0) * x
    k = 1 / ASSUME['tau_bearing']
    warm = rng.uniform(8, 14)                                    # не успел остыть после прошлой смены
    bearing = ambient + lfilter([k], [1, -(1 - k)], target) + warm * (1 - k) ** t
    pressure = 0.15 * x ** 2 * (1 - 0.15 * (flow / SPEC['Q0'] - 0.95))
    pressure = np.where(sep, pressure, 0)

    # Различия между сменами: сеть и трение (ток), калибровка анализатора жира
    current = current * (1 + rng.normal(0, 0.02))
    skim_shift = rng.normal(0, 0.0015)

    # Показания датчиков: шум и запаздывание анализатора жира на 20 с
    lag = lambda s: pd.Series(s).shift(20).to_numpy()
    df = pd.DataFrame({
        'timestamp': start + pd.to_timedelta(t, unit='s'),
        'phase': np.select([t < up, sep], ['runup', 'separation'], 'stop'),
        'rpm': rpm + rng.normal(0, 8, n),
        'vibration': np.abs(vib * rng.lognormal(0, 0.10, n)),
        'bearing_temp': bearing + rng.normal(0, 0.15, n),
        'motor_current': np.maximum(current + rng.normal(0, 0.04, n), 0),
        'feed_flow': np.where(sep, flow + rng.normal(0, 5, n), 0),
        'feed_temp': temp + rng.normal(0, 0.1, n),
        'skim_pressure': np.where(sep, pressure + rng.normal(0, 0.001, n), 0),
        'feed_fat': fat_in + rng.normal(0, 0.02, n),
        'cream_fat': lag(cream) + rng.normal(0, 0.25, n),
        'skim_fat': np.maximum(lag(skim) + skim_shift + rng.normal(0, 0.002, n), 0),
        # истинные значения: только для проверки, детекторам их не показываем
        'true_skim_fat': skim, 'true_sludge_fill': fill, 'true_cream_share': share})

    # Отказы датчиков и разметка
    if fault == 'sensor_stuck':
        df.loc[a:b - 1, 'skim_fat'] = df.loc[a, 'skim_fat']
        label[a:b] = fault
    elif fault == 'sensor_spike':
        hits = rng.choice(np.arange(a, b), 8, replace=False)
        df.loc[hits, 'vibration'] *= rng.uniform(3, 6, 8)
        label[hits] = fault
    elif fault == 'imbalance':
        label[:up + work] = fault
    elif fault == 'sludge_overfill':
        label[a:up + work] = fault
    elif fault:
        label[a:b] = fault
    if wear.any():
        label[:] = 'bearing_wear'
    df['label'] = label
    return df
