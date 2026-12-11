# clima-ensambles · detalles técnicos

Pronóstico global del tiempo a 6 horas con una red AFNO de la familia de FourCastNet, entrenada con ERA5 a 5,625° y desenrollada de forma autorregresiva. La incertidumbre sale de un ensamble de 50 miembros que combina perturbaciones de condiciones iniciales con ruido del modelo entrenado con CRPS justo. La evaluación sigue a WeatherBench 2. La explicación para no especialistas está en el [README](README.md).

## Cómo funciona

```mermaid
flowchart LR
    A[("ERA5 · WeatherBench 2<br/>1990-2022 · 64×32 · cada 6 h")] --> B["memmap local<br/>18 canales + estáticos + forzantes solares"]
    B --> C["AFNO<br/>parches 2×2 · 8 bloques · mezcla espectral"]
    C --> D["paso residual<br/>estado + σΔ · f(estado)"]
    D -- "rollout 1 → 2 → 4 pasos" --> C
    D --> E["ensamble de 50<br/>condiciones iniciales perturbadas + ruido aprendido"]
    E --> F["evaluación 2020<br/>RMSE · ACC · CRPS · rangos · Brier · ROC"]
    E --> G["visor<br/>HTML liviano + datos aparte"]
```

- **Datos.** ERA5 regrillado por WeatherBench 2 a 64×32 (5,625°), cada 6 horas. Son 18 canales: `t2m`, `u10`, `v10`, `msl`; `z`, `t`, `u`, `v` en 250, 500 y 850 hPa; `q` en 500 y 850 hPa. Entrenamiento 1990-2017, validación 2018-2019, prueba 2020.
- **Entrada de la red: 33 canales.** Los 18 del estado normalizados, 6 estáticos (máscara tierra-mar, geopotencial de superficie y seno y coseno de latitud y longitud), 5 forzantes (insolación en el tope de la atmósfera y seno y coseno del día del año y de la hora) y 4 de ruido.
- **AFNO.** Parches de 2×2 que dan 512 tokens de dimensión 256, y 8 bloques. Cada bloque hace LayerNorm, mezcla espectral y MLP. La mezcla espectral aplica una FFT 2D, un MLP complejo de dos capas compartido entre frecuencias y diagonal en 8 bloques de canales, un softshrink y la FFT inversa: es una convolución global con costo casi lineal en la cantidad de tokens. Son 4,7 millones de parámetros. La mezcla espectral corre siempre en float32 aunque el resto use bfloat16.
- **SFNO, la misma red sobre la esfera** (`configs/sfno.yaml`, implementada y probada, todavía sin entrenar con datos reales). Cambia solo la mezcla global de cada bloque: el resto de la red, los parches, la cabeza y el entrenamiento son los de la AFNO, así que una comparación entre las dos aísla ese cambio. La FFT 2D trata a la latitud como si fuera periódica y pega el polo norte con el polo sur. La SFNO usa en cambio la transformada en armónicos esféricos, escrita en PyTorch sin dependencias nuevas: FFT en longitud y, para cada orden $m$, una proyección sobre los polinomios de Legendre asociados normalizados $\bar P_\ell^m$ evaluados en las 16 latitudes de los tokens:

$$
\hat u_\ell^m = \sum_{j} A^m_{\ell j}\, \tilde u^m(\phi_j),
\qquad
A^m = \big(W^{1/2} Y^m\big)^{+}\, W^{1/2},
\qquad
Y^m_{j\ell} = \bar P_\ell^m(\sin\phi_j),
\qquad
W = \operatorname{diag}(\cos\phi_j)
$$

Es una inversa exacta por mínimos cuadrados pesados por área para campos de banda limitada ($\ell < 16$). El filtro es isótropo: una ganancia compleja por grado $\ell$ y por canal, y una mezcla compleja entre canales por bloques que no depende de $\ell$ ni de $m$, de modo que no hay costura en los polos ni una dirección preferida:

$$
\hat v_\ell^m = \big(g_\ell \odot \hat u_\ell^m\big)\, K,
\qquad
v = u + \mathcal{S}^{-1}\big(\hat v\big)
$$

Tiene 4,6 millones de parámetros, casi los mismos que la AFNO. Los tests verifican la ortonormalidad de los polinomios, la ida y vuelta exacta, que un campo que va de polo a polo es un solo armónico (la FFT plana lo reparte entre muchas frecuencias) y que el filtro conmuta con girar el planeta en longitud y con invertir norte y sur.

- **Paso residual.** La red predice el cambio en 6 horas, medido en desvíos típicos de ese cambio. La cabeza arranca en cero, así que al inicio el modelo es exactamente la persistencia:

$$
x_{t+1} = x_t + \sigma_{\Delta} \odot f_\theta\big(x_t,\ \text{forzantes}_t,\ \text{ruido}\big)
$$

- **Pérdida ponderada por latitud.** La grilla equiangular sobrerrepresenta los polos, así que cada fila pesa según el coseno de su latitud:

$$
w_j = \frac{\cos(\phi_j)}{\frac{1}{H}\sum_{k}\cos(\phi_k)}
$$

$$
\mathcal{L} = \frac{1}{CHW}\sum_{c,j,i} w_j\,\left(\frac{\hat x_{c,j,i} - x_{c,j,i}}{\sigma_{\Delta,c}}\right)^2
$$

- **Entrenamiento por etapas** (`configs/principal.yaml`, lote de 16, AdamW con coseno y bfloat16). Desenrollar varios pasos con la pérdida sobre toda la trayectoria enseña a no amplificar los propios errores:

| Etapa | Qué hace | Épocas | Learning rate |
|---|---|---|---|
| 1 | rollout de 1 paso, MSE | 40 | 5e-4 |
| 2 | rollout de 2 pasos, MSE | 6 | 1e-4 |
| 3 | rollout de 4 pasos, MSE | 4 | 5e-5 |
| 4 | rollout de 2 pasos, CRPS justo con 2 miembros | 6 | 5e-5 |

- **CRPS justo.** En la etapa 4 la red recibe ruido espacialmente suave en 4 canales y se entrena con el CRPS sin sesgo por tamaño de ensamble ([Ferro, 2014](https://doi.org/10.1002/qj.2270)). Con $M$ miembros $x_i$ y la verdad $y$:

$$
\mathrm{CRPS}_{\text{justo}} = \frac{1}{M}\sum_{i=1}^{M}\lvert x_i - y\rvert \;-\; \frac{1}{2M(M-1)}\sum_{i=1}^{M}\sum_{j=1}^{M}\lvert x_i - x_j\rvert
$$

- **Ensamble.** El miembro 0 es el control: sin perturbación y con ruido cero. El resto suma a las condiciones iniciales un campo gaussiano suave (`ic_scale: 0.5` desvíos de la tendencia de 6 horas, `length_scale: 6`), independiente por canal, y muestrea los canales de ruido del modelo en cada paso.
- **Métricas.** RMSE y dispersión se agregan como en WeatherBench 2, con la raíz después de promediar sobre inicializaciones. La dispersión lleva la corrección por tamaño finito:

$$
\mathrm{RMSE} = \sqrt{\frac{1}{N}\sum_{n=1}^{N}\overline{w\,(\hat x_n - x_n)^2}}
$$

$$
\text{dispersión} = \sqrt{\frac{M+1}{M}\cdot\frac{1}{N}\sum_{n=1}^{N}\overline{w\,\operatorname{Var}_m(x_{n,m})}}
$$

- **ACC**, sin centrar, contra una climatología por mes y hora interpolada linealmente entre meses:

$$
\mathrm{ACC} = \frac{\overline{w\,f'\,o'}}{\sqrt{\overline{w\,f'^2}\;\overline{w\,o'^2}}}
$$

- **Intervalos de confianza.** Bootstrap por bloques circulares sobre las inicializaciones, con 1.000 remuestreos al 95%. El bloque cubre el largo de un pronóstico, porque pronósticos vecinos comparten errores. Las diferencias entre estrategias usan las mismas fechas y el mismo remuestreo, así que el intervalo es pareado.
- **Error según la latitud.** La evaluación guarda además el error y la dispersión por fila de latitud y el MSE de cada inicialización en tres franjas: polos ($\lvert\phi\rvert \ge 60°$), latitudes medias (entre 20° y 60°) y trópicos ($\lvert\phi\rvert < 20°$). Es donde se espera que la SFNO cambie algo, porque es donde la FFT plana se equivoca de geometría.
- **Comparación entre modelos.** `comparar_modelos.py` mide la mejora de cada modelo frente al primero con el mismo bootstrap pareado: mismas fechas y mismo remuestreo para los dos. Con $e_A$ y $e_B$ los errores del modelo de referencia y del nuevo:

$$
\text{mejora} = 100\left(1 - \frac{e_B}{e_A}\right)
$$

Se calcula para el RMSE de la media global y en los polos y para el CRPS. Si los modelos se evaluaron sobre fechas distintas, la mejora no se calcula.

- **Horizonte útil.** El plazo en que el ACC cruza 0,6, interpolado entre plazos, con su intervalo bootstrap.
- **Eventos.** "Sobre el percentil 90" por punto de grilla, mes y hora, calculado con 1990-2017. La probabilidad pronosticada es la fracción de miembros que lo supera. Se reportan Brier, Brier justo, su descomposición, el Brier skill score contra la climatología y el área bajo la curva ROC, por región.
- **Visor.** Sin dependencias externas. Los campos van cuantizados: la media en uint16 y los desvíos de cada miembro en int8, todo comprimido con gzip. Hay dos formas: un solo HTML con los datos embebidos en base64, que se abre con doble clic, y la que se publica en GitHub Pages, un HTML de 125 kB que baja los datos de `docs/visor.bin` (5,8 MB). Así un cambio de texto en la plantilla cuesta kilobytes en la historia de git y no 8 MB.

## Las mediciones, con su nombre técnico

Todos los valores son de la evaluación sobre 2020: 181 inicializaciones, una cada 2 días, 20 pasos (5 días) y 50 miembros con la estrategia `ci+ruido`.

| Medición | Resultado | De dónde sale |
|---|---|---|
| RMSE de z500 a 1, 3 y 5 días, media del ensamble | 83, 251 y 433 m²/s² | `runs/evaluacion/metrics.csv` |
| RMSE de z500, control | 90, 299 y 562 m²/s² | ídem |
| RMSE de z500, persistencia y climatología | 577, 924 y 1021; 809 | ídem |
| RMSE de t2m a 1 y 5 días, media y control | 0,74 y 1,55 K; 0,74 y 1,88 K | ídem |
| RMSE de u10 a 1 y 5 días, media y control | 0,82 y 2,40 m/s; 0,85 y 3,11 m/s | ídem |
| ACC del control en z500 a 1, 3 y 5 días | 0,99, 0,93 y 0,77 | ídem |
| Mejora de RMSE de la media frente al control a 5 días | 23% en z500, 18% en t2m, 23% en u10 | `runs/evaluacion/scorecard.csv` |
| Dispersión sobre RMSE de la media, 3 a 5 días | 0,95 | `metrics.csv`, columna `spread_skill` |
| Dispersión sobre RMSE de la media, 6 horas y 1 día | cerca de 2,3 y de 1,2 en z500; de 2,3 y de 1,45 en t2m, leído de `estrategias.png` | `runs/comparacion` |
| Área ROC de `t2m > p90`, global, a 1 y 5 días | 0,93 y 0,84 | `runs/evaluacion/eventos.csv` |
| Área ROC de `t2m > p90`, Sudamérica, a 1 y 5 días | 0,91 y 0,82 | ídem |
| Brier skill score de `t2m > p90`, global, a 1 día | 0,46 | ídem |
| CRPS de `ci+ruido` frente a `ci` a 5 días | 8% mejor en z500 | `runs/comparacion/comparacion_ensambles.csv`, 121 inicializaciones y 30 miembros |
| Dispersión sobre RMSE de `ruido` y `mc_dropout` | 0,6 a 0,7 | ídem |
| Frecuencia observada de `t2m > p90` en 2020, global y Sudamérica | 0,18 y 0,15 | `runs/evaluacion/eventos.csv`, columna `base_rate` |

**Sobre estos números.** Salen de la primera evaluación, que promediaba el RMSE de cada inicialización (la convención de WeatherBench 1), usaba un ACC centrado y una climatología sin interpolar, y no guardaba los valores por inicialización. Por eso todavía no tienen intervalo. El código actual agrega como WeatherBench 2, evalúa 10 días y calcula los intervalos. `medir_todo.bat` regenera todo y deja además el RMSE con la convención vieja en `det_rmse_por_inicio` y `mean_rmse_por_inicio`, para seguir comparando con WeatherBench 1. Con la raíz después de promediar, los RMSE van a dar algo más altos. El último paso, `resumen_resultados.py`, deja en `runs/resumen/resumen.md` las tablas y viñetas del README y del README.en y las filas de esta tabla ya armadas con sus intervalos, cada una con el archivo del que sale.

### Contra WeatherBench 1, a la misma resolución

Los valores publicados son de [Rasp y Thuerey (2021)](https://arxiv.org/abs/2008.08626), tabla 1: RMSE ponderado por latitud y promediado sobre pronósticos, a 5,625°, sobre 2017-2018. Los de este proyecto son sobre 2020, así que la comparación es orientativa.

| Modelo | z500 a 3 días | z500 a 5 días | t2m a 5 días |
|---|---|---|---|
| Persistencia, publicada | 936 | 1033 | 3,27 |
| Persistencia, este proyecto | 924 | 1021 | 2,87 |
| Climatología semanal, publicada | 816 | 816 | 3,19 |
| Climatología por mes y hora, este proyecto | 810 | 810 | 2,51 |
| IFS T42 | 489 | 743 | 3,69 |
| **Control, este proyecto** | **299** | **562** | **1,88** |
| ResNet continuo preentrenado con CMIP | 284 | 499 | 1,92 |
| IFS T63 | 268 | 463 | 2,44 |
| **Media del ensamble, este proyecto** | **251** | **433** | **1,55** |
| IFS operativo | 154 | 334 | 1,77 |

Que la persistencia y la climatología propias coincidan con las publicadas a menos del 2% en z500 indica que la métrica está bien implementada. La media de un ensamble no es comparable uno a uno con un pronóstico determinístico, porque promediar suaviza los campos y eso baja el RMSE.

## Reproducirlo

```bash
python scripts/download_era5.py --out data/era5_64x32 --start 1990 --end 2022
python scripts/compute_stats.py --data data/era5_64x32 --start 1990-01-01 --end 2017-12-31T18
python scripts/train.py --config configs/principal.yaml
python scripts/evaluate.py --checkpoints runs/afno/best.pt --start 2020-01-01 --end 2020-12-31T18 --steps 40 --members 50 --out runs/evaluacion
python scripts/compare_ensembles.py --checkpoints runs/afno/best.pt --start 2020-01-01 --end 2020-12-31T18 --every 12 --members 30 --out runs/comparacion
python scripts/calibrate_ensemble.py --checkpoints runs/afno/best.pt --start 2019-01-01 --end 2019-12-31T18 --every 12 --members 30 --out runs/calibracion
python scripts/forecast.py --checkpoints runs/afno/best.pt --init 2020-12-28T00 --steps 40 --members 50 --out runs/pronostico
python scripts/viewer.py --checkpoints runs/afno/best.pt --init 2020-12-28T00 --members 20 --out docs/index.html --data-file visor.bin
python scripts/caso_ola_de_calor.py --checkpoints runs/afno/best.pt --start 2020-01-01 --end 2020-12-31T18 --days 7 --members 50 --out runs/caso
python scripts/resumen_resultados.py --runs runs --out runs/resumen/resumen.md
```

La SFNO se entrena y se compara con la AFNO así:

```bash
python scripts/train.py --config configs/sfno.yaml
python scripts/evaluate.py --checkpoints runs/sfno/best.pt --start 2020-01-01 --end 2020-12-31T18 --steps 40 --members 50 --out runs/evaluacion_sfno
python scripts/comparar_modelos.py --metrics runs/evaluacion/metrics.json runs/evaluacion_sfno/metrics.json --labels AFNO SFNO --out runs/arquitecturas
```

| Archivo que queda | Qué tiene |
|---|---|
| `runs/evaluacion/metrics.json` | todas las métricas por plazo y canal, con `intervals` y `horizon_days` |
| `runs/evaluacion/por_inicio.npz` | MSE, varianza, CRPS y ACC de cada inicialización, también por franja de latitud, para rehacer cualquier intervalo |
| `runs/evaluacion/por_latitud.npz` | RMSE del control y de la media y dispersión por fila de latitud |
| `runs/evaluacion/metrics.csv`, `scorecard.csv`, `eventos.csv` | las tablas del README |
| `runs/evaluacion/skill.png`, `horizonte.png`, `scorecard.png`, `confiabilidad.png` | las figuras |
| `runs/comparacion/comparacion_ensambles.csv`, `estrategias.png` | la comparación de estrategias, con el intervalo pareado del CRPSS |
| `runs/calibracion/calibracion.png` | CRPS y dispersión sobre error según el tamaño de la perturbación inicial |
| `runs/caso/caso.json`, `caso_ola_de_calor.png` | el caso de estudio de calor en Buenos Aires |
| `runs/resumen/resumen.md` | todos los números en un archivo y los bloques listos para pegar en los README y en esta página |
| `runs/arquitecturas/modelos.csv`, `mejoras.csv`, `mejoras.png`, `latitudes.png` | AFNO contra SFNO: error por plazo, mejora pareada con su intervalo y error según la latitud |

La calibración se hace sobre 2019 a propósito: elegir `ic_scale` mirando 2020 sería ajustar sobre el año de prueba.

## Correrlo

```bash
git clone https://github.com/francataldi/clima-ensambles && cd clima-ensambles
pip install -e ".[dev]"
python -m pytest -q
```

Para probar todo en minutos y en CPU, con datos sintéticos:

```bash
python scripts/make_synthetic.py --out data/sintetico
python scripts/compute_stats.py --data data/sintetico --start 2017-01-01 --end 2018-12-31T18
python scripts/train.py --config configs/sintetico_cpu.yaml
```

| Qué | Comando | Cuánto tarda |
|---|---|---|
| Bajar ERA5 1990-2022, unos 7 GB | `scripts/download_era5.py` | ~2,5 h |
| Estadísticas y climatología | `scripts/compute_stats.py` | minutos |
| Entrenar las 4 etapas | `scripts/train.py --config configs/principal.yaml` | ~6 h |
| Evaluar 2020 a 10 días con 50 miembros | `scripts/evaluate.py` | ~1 h |
| Comparar las 4 estrategias de ensamble | `scripts/compare_ensembles.py` | ~30 min |
| Barrer la perturbación inicial sobre 2019 | `scripts/calibrate_ensemble.py` | ~30 min |
| Scorecard desde un `metrics.json` | `scripts/scorecard.py` | segundos |
| Pronóstico y pluma para un punto | `scripts/forecast.py` | segundos |
| Armar el visor | `scripts/viewer.py` | segundos |
| Rearmar el visor sin correr el modelo | `scripts/viewer.py --rebuild docs/index.html --out docs/index.html --data-file visor.bin` | segundos |
| Comparar evaluaciones de varios modelos | `scripts/comparar_modelos.py` | segundos |
| Juntar los números y armar los bloques para pegar | `scripts/resumen_resultados.py` | segundos |
| Todo, desde la descarga, en Windows | `entrenar_todo.bat` | una noche |
| Solo las mediciones y el visor, en Windows | `medir_todo.bat` | ~2 h |
| Dos semillas más, evaluadas en 2020, en Windows | `entrenar_semillas.bat` | ~2 noches |
| Entrenar la SFNO, calibrarla, evaluarla y compararla con la AFNO, en Windows | `entrenar_sfno.bat` | ~9 h |
| Que la PC no se suspenda mientras corre | `mantener_despierta.bat` | lo lanzan los demás |

Los tiempos de evaluación a 10 días, comparación, calibración, semillas y SFNO son estimaciones a partir de la evaluación a 5 días, que tardó 30 minutos. El entrenamiento retoma solo desde `runs/afno/state.pt` si se corta, y con `--until-stage N` frena al terminar una etapa. Los `.bat` saltean los pasos que ya terminaron.

## Qué hay en el repo

```
clima/
  channels.py             los 18 canales y los campos estáticos
  solar.py                insolación en el tope de la atmósfera y features de tiempo
  data/                   conversión de WeatherBench 2 a memmap, estadísticas, climatología, dataset
  models/afno.py          AFNO: parches, mezcla espectral por bloques, cabeza en cero
  models/sfno.py          SFNO: armónicos esféricos en PyTorch y filtro isótropo, sobre la misma red
  models/forecaster.py    paso residual, rollout, ruido del modelo, pérdidas
  noise.py                ruido gaussiano suave y CRPS justo en torch
  ensemble.py             perturbaciones de condiciones iniciales y las 4 estrategias
  metrics.py              RMSE, ACC, CRPS, dispersión, rangos, Brier, ROC, bootstrap por bloques
  events.py               eventos sobre el percentil 90 por región
  evaluate.py             evaluación por inicialización, intervalos, horizonte útil y error por latitud
  compare.py              comparación de estrategias y barrido de la perturbación inicial
  scorecard.py, plots.py  scorecard y figuras con un estilo común
  forecast.py             pronóstico para una fecha y pluma en un punto
  caso.py                 caso de estudio: chance de calor extremo en un punto según la anticipación
  comparar_modelos.py     varios modelos sobre las mismas fechas, con mejora pareada y error por latitud
  resumen.py              todos los números de runs/ en un archivo y bloques listos para pegar
  viewer.py, viewer.html  visor interactivo: un solo HTML, o HTML liviano con los datos aparte
  train.py                etapas, retoma, registro por época
scripts/                  un punto de entrada por paso
configs/                  principal.yaml (AFNO), sfno.yaml (SFNO) y sintetico_cpu.yaml (prueba rápida)
docs/                     visor publicado en GitHub Pages e imágenes del README
tests/                    112 pruebas con pytest, también en CI sobre Ubuntu y Windows
*.bat                     entrenar_todo, medir_todo, entrenar_semillas, entrenar_sfno y mantener_despierta
```

## Limitaciones

- **Resolución de 5,625°.** No es comparable con IFS, GraphCast o FourCastNet a 0,25°. El paso siguiente es 1,5° (240×121).
- **Una sola semilla de entrenamiento.** No se sabe cuánto varían las métricas entre corridas. `entrenar_semillas.bat` entrena y evalúa dos más.
- **Sobredispersión en el primer día.** La perturbación inicial es igual para todos los canales, en unidades de la tendencia de 6 horas, y no respeta balances entre variables. `calibrate_ensemble.py` mide cuánto conviene achicarla.
- **Climatología y umbrales por mes y hora**, con 28 años. WeatherBench 2 usa día del año y hora con suavizado, sobre 1990-2019.
- **FFT plana sobre una grilla de latitud y longitud.** Los polos quedan tratados como un borde periódico más. La SFNO de `configs/sfno.yaml` lo evita, pero todavía no se entrenó con datos reales: no hay números de ella.
- **Sin precipitación** y con evaluación contra ERA5, que es un reanálisis.
- **Sin pesos publicados.** Reproducir el visor exige entrenar.

## Créditos

- Datos: [ERA5](https://cds.climate.copernicus.eu/) de Copernicus y ECMWF, a través de [WeatherBench 2](https://sites.research.google/weatherbench/) ([Rasp et al., 2024](https://arxiv.org/abs/2308.15560)).
- Costas del visor: [Natural Earth](https://www.naturalearthdata.com/).
- AFNO: [Guibas et al., 2021](https://arxiv.org/abs/2111.13587). FourCastNet: [Pathak et al., 2022](https://arxiv.org/abs/2202.11214). SFNO: [Bonev et al., 2023](https://arxiv.org/abs/2306.03838).
- CRPS justo: [Ferro, 2014](https://doi.org/10.1002/qj.2270).
- Baselines a 5,625°: [Rasp et al., 2020](https://arxiv.org/abs/2002.00469) y [Rasp y Thuerey, 2021](https://arxiv.org/abs/2008.08626).
