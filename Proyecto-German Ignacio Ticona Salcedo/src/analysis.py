"""
Componentes 4 y 5: Analisis de estado transitorio (warm-up) y Replicas + Intervalos de Confianza
"""
import numpy as np
import pandas as pd
from scipy import stats
from simulation import run_single_replication, run_single_replication_autoscale

LAMBDA_NORMAL = 0.5168
LAMBDA_PEAK = 3.9
SVC_MU = 0.3979
SVC_SIGMA = 0.1011

BASE_SEED = 1000  # semilla base documentada; cada replica usa BASE_SEED + indice


def warmup_timeseries(df, dur_normal, bin_sec=30):
    """Serie de tiempo de time_in_system promedio por bins de tiempo, solo tramo normal,
    para visualizar el sesgo inicial de sistema vacio (warm-up)."""
    normal = df[~df["is_peak"] & ~df["rejected"]].copy()
    normal["bin"] = (normal["t_arrival"] // bin_sec).astype(int)
    serie = normal.groupby("bin")["time_in_system"].mean()
    serie.index = serie.index * bin_sec
    return serie


def run_replications(n_reps, scenario_fn, **kwargs):
    """Ejecuta n_reps replicas independientes con semillas BASE_SEED+i, devuelve DataFrame largo."""
    frames = []
    for i in range(n_reps):
        seed = BASE_SEED + i
        df, dur_normal, dur_peak = scenario_fn(seed=seed, **kwargs)
        frames.append(df)
    return pd.concat(frames, ignore_index=True), dur_normal, dur_peak


def peak_metric_per_replication(df_long, warmup_sec=300):
    """Para cada replica (seed), calcula: tasa de rechazo global y tiempo medio en sistema
    durante el pico (entre los votos completados), que es la metrica principal."""
    out = []
    for seed, g in df_long.groupby("seed"):
        peak = g[g["is_peak"]]
        completed_peak = peak[~peak["rejected"]]
        out.append(dict(
            seed=seed,
            n_votos=len(g),
            tasa_rechazo=g["rejected"].mean(),
            tiempo_medio_pico=completed_peak["time_in_system"].mean() if len(completed_peak) else np.nan,
            pct_bajo_2s_pico=(completed_peak["time_in_system"] < 2).mean() if len(completed_peak) else np.nan,
        ))
    return pd.DataFrame(out)


def optimal_n_replications(sample_std, sample_mean, rel_error=0.05, confidence=0.95):
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    E = rel_error * sample_mean
    n = (z * sample_std / E) ** 2
    return int(np.ceil(n))


def confidence_interval(values, confidence=0.95):
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = values.mean()
    sem = stats.sem(values)
    half = sem * stats.t.ppf((1 + confidence) / 2, n - 1)
    return mean, mean - half, mean + half, half


if __name__ == "__main__":
    # --- Warm-up: una replica larga del escenario (a), tramo normal ---
    df_a, dur_normal_a, dur_peak_a = run_single_replication(
        seed=BASE_SEED, scenario="a", n_instances=1,
        lambda_normal=LAMBDA_NORMAL, lambda_peak=LAMBDA_PEAK, svc_mu=SVC_MU, svc_sigma=SVC_SIGMA)
    serie = warmup_timeseries(df_a, dur_normal_a)
    print("Serie de warm-up (primeros 10 bins de 30s, tramo normal):")
    print(serie.head(10))
    print("...")
    print("Media global tramo normal (sin recortar):", serie.mean())
    print("Media tramo normal recortando primeros 300s:", serie[serie.index >= 300].mean())

    # --- Piloto de 10 replicas para escenario recomendado (b) autoescalado ---
    print("\n--- Piloto n=10 replicas, escenario (b) autoescalado ---")
    df_pilot, _, _ = run_replications(10, run_single_replication_autoscale,
                                        lambda_normal=LAMBDA_NORMAL, lambda_peak=LAMBDA_PEAK,
                                        svc_mu=SVC_MU, svc_sigma=SVC_SIGMA)
    metr_pilot = peak_metric_per_replication(df_pilot)
    print(metr_pilot)
    n_opt = optimal_n_replications(metr_pilot["tiempo_medio_pico"].std(ddof=1),
                                     metr_pilot["tiempo_medio_pico"].mean())
    print(f"\nN optimo de replicas (error 5%, confianza 95%) basado en el piloto: {n_opt}")

    mean, lo, hi, half = confidence_interval(metr_pilot["tiempo_medio_pico"])
    print(f"IC95% tiempo medio en sistema (pico), piloto n=10: {mean:.4f}s  [{lo:.4f}, {hi:.4f}]")
