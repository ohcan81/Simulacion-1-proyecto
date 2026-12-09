# Proyecto 26 — Simulación de un Sistema de Votación Electrónica bajo Estrés

**Materia:** Simulación (MOD600) — UBI La Paz
**Estudiante:** Ticona Salcedo German Ignacio
**Docente:** MSc. Lic. Andrés Grover Albino Chambi

## Problema

El Tribunal Electoral implementará un sistema de votación electrónica para una
consulta universitaria con 10,000 votantes habilitados, en una ventana de 2
horas (8:00–10:00). El servidor procesa 150 votos/minuto, pero se espera que
el 70% de los votantes (7,000 personas) voten en los últimos 30 minutos.

**Pregunta de decisión:** ¿el servidor actual soporta ese pico, o se necesita
autoescalado hasta 300 votos/minuto?

## Contenido del repositorio

```
notebook/   -> proyecto_ticonasalcedo_german.ipynb (notebook completo y ejecutado)
informe/    -> informe_ticonasalcedo_german.pdf (informe ejecutivo, 4 páginas)
src/        -> módulos de Python reutilizados por el notebook
                 fitting.py     : ingesta, limpieza y ajuste de distribuciones (K-S)
                 simulation.py  : modelo de eventos discretos en SimPy
                 analysis.py    : análisis de warm-up, réplicas e intervalos de confianza
datos/      -> P26_TICONA_SALCEDO_GERMAN.csv (dataset real, 1400 observaciones)
figuras/    -> gráficos exportados por el notebook (.png)
```

## Metodología (resumen)

1. **Ajuste de distribuciones**: tiempo entre llegadas ~ Exponencial (λ̂≈0.517,
   K-S p≈0.62); tiempo de servicio ~ Normal truncada (μ̂≈0.398s, σ̂≈0.101s,
   K-S p≈0.89). Ambos validados con `scipy.stats.kstest`, sin rechazar H0.
2. **Reproducibilidad**: semilla base documentada (`numpy.random.default_rng`,
   `BASE_SEED = 1000`), `BASE_SEED + i` por réplica.
3. **Modelo SimPy**: dos recursos en serie (verificación de identidad +
   procesamiento del voto) y cola con capacidad finita en tiempo de espera
   (reneging a los 10s = voto rechazado).
4. **Estado transitorio**: se descartan los primeros 5 minutos del tramo
   normal (arranque con sistema vacío); el tramo de pico se analiza completo.
5. **Réplicas e IC**: 5 réplicas independientes por escenario, IC95% sobre
   tasa de rechazo y tiempo medio en sistema durante el pico.

## Escenarios comparados

| Escenario | Tasa de rechazo (IC95%) | Tiempo medio en sistema, pico (IC95%) | % votos < 2s |
|---|---|---|---|
| (a) 1 instancia | 70.5% [69.7%, 71.3%] | 4.79s [3.95, 5.62] | 21.8% |
| (b) Autoescalado 1→3 | 0.0% [0.0%, 0.0%] | 0.49s [0.48, 0.49] | 100.0% |
| (c) Ventana de 3h | 0.0% [0.0%, 0.0%] | 1.18s [1.08, 1.28] | 86.0% |

## Recomendación

**Aprobar el autoescalado hasta 3 instancias** durante los últimos 30 minutos
de la ventana de votación: es la única opción que cumple ambas metas del
proyecto (0% de rechazo y 100% de votos procesados en menos de 2 segundos) de
forma consistente entre réplicas. El detalle completo está en
`informe/informe_ticonasalcedo_german.pdf` y en el notebook.

## Cómo ejecutar

Requiere **Python 3.12**.

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute notebook/proyecto_ticonasalcedo_german.ipynb
```

El notebook corre de principio a fin sin intervención manual y genera las
figuras en el directorio de trabajo.
