"""
Componente 3: Modelo de eventos discretos (SimPy)
Sistema de votacion electronica - Proyecto 26

Recursos:
  1) verificacion : verificacion de identidad del votante (rapida, alta capacidad -> nunca es cuello de botella)
  2) procesamiento : registro/tabulacion del voto (lento, capacidad = n_instancias)

Cola: el buffer de "procesamiento" es finito en el sentido de TIEMPO DE ESPERA (reneging):
si un voto espera mas de TIMEOUT_SEC segundos para entrar a "procesamiento", el votante
abandona (timeout del cliente) y el voto se cuenta como RECHAZADO.

Capacidad de 1 instancia = 150 votos/min = 1 / 0.4s -> exactamente 1 "slot" de procesamiento
cuando el tiempo medio de servicio es 0.4s (consistente con el enunciado).
"""
import simpy
import numpy as np
import pandas as pd

VERIF_CAPACITY = 10          # nunca es el cuello de botella (paso rapido y paralelizable)
VERIF_TIME_MEAN = 0.05       # s
TIMEOUT_SEC = 10.0           # un votante abandona si espera > 10s para ser procesado
TARGET_SLA_SEC = 2.0         # metrica objetivo del enunciado


def make_service_time_sampler(rng, mu, sigma):
    def sampler():
        # Normal truncada en 0 (tiempos negativos no existen)
        t = rng.normal(mu, sigma)
        return max(t, 0.01)
    return sampler


def arrival_schedule(scenario, rng, lambda_normal, lambda_peak, total_voters=10_000):
    """
    Genera la secuencia de tiempos de llegada (segundos desde el inicio de la ventana)
    como un proceso de Poisson NO homogeneo por tramos (arribos exponenciales dentro de cada tramo).
    Devuelve lista de tiempos de llegada ordenada.
    scenario: 'a' o 'b' -> ventana 2h (90 min normal + 30 min pico)
              'c'        -> ventana 3h (150 min normal + 60 min pico, mismo total de votantes)
    """
    if scenario in ("a", "b"):
        dur_normal, dur_peak = 90 * 60, 30 * 60
        lam_normal_eff = lambda_normal
        lam_peak_eff = lambda_peak
    elif scenario == "c":
        # Ampliar la ventana a 3h manteniendo los MISMOS 10,000 votantes y la MISMA proporcion
        # 30% normal / 70% pico, pero repartidos en 150 min y 60 min respectivamente
        # (el doble de tiempo que en (a)/(b) para cada tramo) -> las tasas se reducen a la mitad.
        dur_normal, dur_peak = 150 * 60, 60 * 60
        lam_normal_eff = (0.30 * total_voters) / dur_normal
        lam_peak_eff = (0.70 * total_voters) / dur_peak
    else:
        raise ValueError(scenario)
    lambda_normal = lam_normal_eff

    times = []
    t = 0.0
    while t < dur_normal:
        t += rng.exponential(1.0 / lambda_normal)
        if t < dur_normal:
            times.append(t)
    t = dur_normal
    end = dur_normal + dur_peak
    while t < end:
        t += rng.exponential(1.0 / lam_peak_eff)
        if t < end:
            times.append(t)
    # limitamos a los 10,000 votantes habilitados (si el proceso estocastico genero de mas)
    times = times[:total_voters]
    return times, dur_normal, dur_peak


def run_single_replication(seed, scenario, n_instances, lambda_normal, lambda_peak,
                            svc_mu, svc_sigma, total_voters=10_000, max_voters_cap=None):
    rng = np.random.default_rng(seed)
    arrivals, dur_normal, dur_peak = arrival_schedule(scenario, rng, lambda_normal, lambda_peak, total_voters)
    if max_voters_cap:
        arrivals = arrivals[:max_voters_cap]

    env = simpy.Environment()
    verif = simpy.Resource(env, capacity=VERIF_CAPACITY)
    proc = simpy.Resource(env, capacity=n_instances)
    svc_sampler = make_service_time_sampler(rng, svc_mu, svc_sigma)

    records = []  # dict por voto

    def vote_process(vote_id, t_arrival, is_peak):
        with verif.request() as req_v:
            yield req_v
            yield env.timeout(max(rng.exponential(VERIF_TIME_MEAN), 0.005))

        t_ready = env.now
        req_p = proc.request()
        timeout_evt = env.timeout(TIMEOUT_SEC)
        result = yield req_p | timeout_evt

        if req_p not in result:
            # el votante abandono (reneging) -> rechazado
            proc.release(req_p) if req_p.triggered else None
            records.append(dict(vote_id=vote_id, t_arrival=t_arrival, is_peak=is_peak,
                                 wait=env.now - t_ready, service=None,
                                 time_in_system=env.now - t_arrival, rejected=True))
            return

        wait = env.now - t_ready
        svc = svc_sampler()
        yield env.timeout(svc)
        proc.release(req_p)
        records.append(dict(vote_id=vote_id, t_arrival=t_arrival, is_peak=is_peak,
                             wait=wait, service=svc,
                             time_in_system=env.now - t_arrival, rejected=False))

    def generator():
        for i, ta in enumerate(arrivals):
            yield env.timeout(ta - env.now)
            is_peak = ta >= dur_normal
            env.process(vote_process(i, ta, is_peak))

    env.process(generator())
    env.run()

    df = pd.DataFrame(records).sort_values("t_arrival").reset_index(drop=True)
    df["seed"] = seed
    df["scenario"] = scenario
    df["n_instances"] = n_instances
    return df, dur_normal, dur_peak


SCENARIOS = {
    "a_1_instancia":       dict(scenario="a", n_instances=1),
    "b_autoescalado_3":    dict(scenario="b", n_instances=1),   # n_instances se maneja con escalado dinamico, ver run_scenario_b
    "c_ventana_3h":        dict(scenario="c", n_instances=1),
}


def run_single_replication_autoscale(seed, lambda_normal, lambda_peak, svc_mu, svc_sigma,
                                       n_normal=1, n_peak=3, total_voters=10_000):
    """Variante con autoescalado: 1 instancia en tramo normal, hasta n_peak en el tramo pico."""
    rng = np.random.default_rng(seed)
    arrivals, dur_normal, dur_peak = arrival_schedule("a", rng, lambda_normal, lambda_peak, total_voters)

    env = simpy.Environment()
    verif = simpy.Resource(env, capacity=VERIF_CAPACITY)
    proc = simpy.Resource(env, capacity=n_normal)
    svc_sampler = make_service_time_sampler(rng, svc_mu, svc_sigma)
    records = []

    def scale_up(env, proc):
        yield env.timeout(dur_normal)
        proc._capacity = n_peak  # autoescalado: SimPy permite cambiar capacity en caliente

    def vote_process(vote_id, t_arrival, is_peak):
        with verif.request() as req_v:
            yield req_v
            yield env.timeout(max(rng.exponential(VERIF_TIME_MEAN), 0.005))
        t_ready = env.now
        req_p = proc.request()
        timeout_evt = env.timeout(TIMEOUT_SEC)
        result = yield req_p | timeout_evt
        if req_p not in result:
            records.append(dict(vote_id=vote_id, t_arrival=t_arrival, is_peak=is_peak,
                                 wait=env.now - t_ready, service=None,
                                 time_in_system=env.now - t_arrival, rejected=True))
            return
        wait = env.now - t_ready
        svc = svc_sampler()
        yield env.timeout(svc)
        proc.release(req_p)
        records.append(dict(vote_id=vote_id, t_arrival=t_arrival, is_peak=is_peak,
                             wait=wait, service=svc,
                             time_in_system=env.now - t_arrival, rejected=False))

    def generator():
        for i, ta in enumerate(arrivals):
            yield env.timeout(ta - env.now)
            is_peak = ta >= dur_normal
            env.process(vote_process(i, ta, is_peak))

    env.process(generator())
    env.process(scale_up(env, proc))
    env.run()

    df = pd.DataFrame(records).sort_values("t_arrival").reset_index(drop=True)
    df["seed"] = seed
    df["scenario"] = "b"
    df["n_instances"] = "1->3"
    return df, dur_normal, dur_peak


if __name__ == "__main__":
    df, dn, dp = run_single_replication(seed=42, scenario="a", n_instances=1,
                                         lambda_normal=0.5168, lambda_peak=3.9,
                                         svc_mu=0.3979, svc_sigma=0.1011)
    print("Escenario (a) 1 instancia - seed 42")
    print("n votos:", len(df), "| rechazados:", df["rejected"].sum(),
          "| %<2s (no rechazados):", (df.loc[~df.rejected, "time_in_system"] < 2).mean())
    print(df.groupby("is_peak")["time_in_system"].describe())

    df2, _, _ = run_single_replication_autoscale(seed=42, lambda_normal=0.5168, lambda_peak=3.9,
                                                   svc_mu=0.3979, svc_sigma=0.1011)
    print()
    print("Escenario (b) autoescalado 1->3 - seed 42")
    print("n votos:", len(df2), "| rechazados:", df2["rejected"].sum(),
          "| %<2s (no rechazados):", (df2.loc[~df2.rejected, "time_in_system"] < 2).mean())
    print(df2.groupby("is_peak")["time_in_system"].describe())

    df3, _, _ = run_single_replication(seed=42, scenario="c", n_instances=1,
                                        lambda_normal=0.5168, lambda_peak=3.9,
                                        svc_mu=0.3979, svc_sigma=0.1011)
    print()
    print("Escenario (c) ventana 3h, 1 instancia - seed 42")
    print("n votos:", len(df3), "| rechazados:", df3["rejected"].sum(),
          "| %<2s (no rechazados):", (df3.loc[~df3.rejected, "time_in_system"] < 2).mean())
    print(df3.groupby("is_peak")["time_in_system"].describe())
