"""
Componente 1: Ingesta y ajuste de distribuciones (fitting) + prueba K-S
Proyecto 26 - Sistema de votacion electronica
"""
import numpy as np
import pandas as pd
from scipy import stats

def load_and_clean(csv_path):
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])

    raw_n = len(df)

    # --- Hallazgo de calidad de datos ---
    # inter_arrival_time_sec == -1  -> lectura perdida del sensor de timestamps (missing)
    # service_time_ms == -1        -> lectura perdida del tiempo de servicio (missing, va de la mano con el anterior)
    # service_time_ms == 9999      -> coincide 100% con status_code == 504 (timeout de gateway): es un
    #                                  valor centinela de "no hubo tiempo de servicio real", no un dato valido
    sentinel_missing = (df["inter_arrival_time_sec"] == -1) | (df["service_time_ms"] == -1)
    sentinel_timeout = (df["service_time_ms"] == 9999) & (df["status_code"] == 504)

    report = {
        "filas_totales": raw_n,
        "filas_sentinel_missing": int(sentinel_missing.sum()),
        "filas_sentinel_timeout": int(sentinel_timeout.sum()),
        "status_code_counts": df["status_code"].value_counts().to_dict(),
    }

    # Nota: la columna service_time_ms en realidad esta en SEGUNDOS (valores ~0.3-0.5),
    # no en milisegundos; coincide con el parametro del enunciado (Normal, mu=0.4s, sigma=0.1s).
    df = df.rename(columns={"service_time_ms": "service_time_sec"})

    # Para el AJUSTE de distribucion usamos solo votos exitosos (200/201) y sin valores centinela,
    # porque son los que representan el "tiempo de procesamiento de un voto valido" que pide el enunciado.
    clean = df[
        df["status_code"].isin([200, 201])
        & (df["inter_arrival_time_sec"] > 0)
        & (df["service_time_sec"] > 0)
        & (df["service_time_sec"] < 9999)
    ].copy()

    report["filas_limpias_para_fitting"] = len(clean)
    return df, clean, report


def fit_inter_arrival(clean_df):
    """Ajusta el tiempo entre llegadas a Exponencial y valida con K-S."""
    data = clean_df["inter_arrival_time_sec"].values
    loc, scale = stats.expon.fit(data, floc=0)
    lam_hat = 1.0 / scale
    ks_stat, ks_p = stats.kstest(data, stats.expon(loc=loc, scale=scale).cdf)
    return {
        "distribucion": "Exponencial",
        "lambda_hat": lam_hat,
        "scale": scale,
        "ks_stat": ks_stat,
        "ks_p": ks_p,
        "pasa_ks_0.05": bool(ks_p > 0.05),
        "n": len(data),
    }


def fit_service_time(clean_df):
    """Ajusta el tiempo de servicio a Normal y valida con K-S; compara con Log-Normal."""
    data = clean_df["service_time_sec"].values

    mu, sigma = stats.norm.fit(data)
    ks_stat_n, ks_p_n = stats.kstest(data, stats.norm(loc=mu, scale=sigma).cdf)

    shape, loc, scale = stats.lognorm.fit(data, floc=0)
    ks_stat_ln, ks_p_ln = stats.kstest(data, stats.lognorm(s=shape, loc=loc, scale=scale).cdf)

    return {
        "normal": {"mu": mu, "sigma": sigma, "ks_stat": ks_stat_n, "ks_p": ks_p_n,
                    "pasa_ks_0.05": bool(ks_p_n > 0.05)},
        "lognorm": {"shape": shape, "loc": loc, "scale": scale, "ks_stat": ks_stat_ln, "ks_p": ks_p_ln,
                     "pasa_ks_0.05": bool(ks_p_ln > 0.05)},
        "n": len(data),
    }


if __name__ == "__main__":
    df, clean, report = load_and_clean("/mnt/user-data/uploads/P26_TICONA_SALCEDO_GERMAN.csv")
    print(report)
    print()
    print("Inter-arrival fit:", fit_inter_arrival(clean))
    print()
    print("Service time fit:", fit_service_time(clean))
