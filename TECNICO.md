# clima-ensambles · detalles técnicos

Pronóstico global del tiempo a 6 horas con una red AFNO de la familia de FourCastNet, entrenada con ERA5 a 5,625° y desenrollada de forma autorregresiva. La incertidumbre sale de un ensamble de 50 miembros que combina perturbaciones de condiciones iniciales con ruido del modelo entrenado con CRPS justo. La evaluación sigue a WeatherBench 2. La explicación para no especialistas está en el [README](README.md).

## Cómo funciona

```mermaid
flowchart LR
    A[("ERA5 · WeatherBench 2<br/>1990-2021 · 64×32 · cada 6 h")] --> B["memmap local<br/>18 canales + estáticos + forzantes solares"]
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
- **SFNO, la misma red sobre la esfera** (`configs/sfno.yaml`, entrenada con los mismos datos y etapas que la AFNO; los resultados están en [AFNO contra SFNO](#afno-contra-sfno)). Cambia solo la mezcla global de cada bloque: el resto de la red, los parches, la cabeza y el entrenamiento son los de la AFNO, así que una comparación entre las dos aísla ese cambio. La FFT 2D trata a la latitud como si fuera periódica y pega el polo norte con el polo sur. La SFNO usa en cambio la transformada en armónicos esféricos, escrita en PyTorch sin dependencias nuevas: FFT en longitud y, para cada orden $m$, una proyección sobre los polinomios de Legendre asociados normalizados $\bar P_\ell^m$ evaluados en las 16 latitudes de los tokens:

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

- **Ensamble.** El miembro 0 es el control: sin perturbación y con ruido cero. El resto suma a las condiciones iniciales un campo gaussiano suave (`ic_scale` desvíos de la tendencia de 6 horas, `length_scale: 6`; la configuración trae 0,5 y `medir_todo.bat` usa la que elige `calibrate_ensemble.py` con 2019, que hoy es 0,3), independiente por canal, y muestrea los canales de ruido del modelo en cada paso.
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

Todos los valores son de la evaluación sobre 2020: 178 inicializaciones, una cada 2 días, 40 pasos (10 días) y 50 miembros con la estrategia `ci+ruido` y `ic_scale` 0,3 (elegida con 2019). Entre paréntesis, el intervalo del 95% por bootstrap por bloques: 1.000 remuestreos de bloques de 5 inicializaciones seguidas (10 días), para respetar que dos inicializaciones cercanas no son independientes. El RMSE va con la raíz después de promediar (WeatherBench 2).

| Medición | Resultado | De dónde sale |
|---|---|---|
| RMSE de z500, media del ensamble | 1 d: 82,9 (81,7 a 84,0); 3 d: 256 (251 a 262); 5 d: 446 (434 a 456); 10 d: 701 (684 a 719) m²/s² | `runs/evaluacion/metrics.json` |
| RMSE de z500, control | 1 d: 89,8 (88,6 a 91,2); 3 d: 301 (294 a 308); 5 d: 566 (551 a 580); 10 d: 1009 (985 a 1035) | ídem |
| RMSE de z500, pronóstico único (red de la etapa 2, sin el ajuste con CRPS) | 1 d: 84,8 (83,6 a 86,1); 3 d: 258 (253 a 264); 5 d: 480 (468 a 493); 10 d: 886 (861 a 912) | `runs/evaluacion_control_etapa2/metrics.json`, `det_rmse` |
| RMSE de z500, persistencia | 1 d: 579 (568 a 592); 3 d: 929 (906 a 957); 5 d: 1026 (1007 a 1047); 10 d: 1104 (1084 a 1124) | ídem |
| RMSE de z500, climatología | 803 | ídem |
| RMSE de t850, media y control | 5 d: 2,06 (2,02 a 2,10) y 2,54 (2,49 a 2,59) K; 10 d: 2,94 (2,88 a 3,00) y 4,08 (3,99 a 4,17) K | ídem |
| RMSE de t2m, media del ensamble | 1 d: 0,725 (0,714 a 0,736); 3 d: 1,15 (1,13 a 1,17); 5 d: 1,59 (1,55 a 1,63); 10 d: 2,16 (2,09 a 2,22) K | ídem |
| RMSE de t2m, control | 1 d: 0,740 (0,729 a 0,752); 3 d: 1,26 (1,24 a 1,28); 5 d: 1,88 (1,84 a 1,92); 10 d: 2,91 (2,83 a 3,00) K | ídem |
| RMSE de t2m, persistencia y climatología | 1 d: 1,71; 5 d: 2,89; 10 d: 3,17; climatología 2,38 K | ídem |
| RMSE de u10, media y control | 1 d: 0,812 y 0,852; 5 d: 2,45 (2,41 a 2,49) y 3,12 (3,07 a 3,17); 10 d: 3,21 (3,17 a 3,26) y 4,56 (4,50 a 4,63) m/s | ídem |
| RMSE de u10, persistencia y climatología | 1 d: 3,31; 5 d: 4,60; 10 d: 4,79; climatología 3,41 m/s | ídem |
| ACC del control en z500 | 1 d: 0,99; 3 d: 0,93; 5 d: 0,77 (0,76 a 0,78); 10 d: 0,30 (0,28 a 0,33) | ídem |
| Horizonte útil (ACC sobre 0,6), control y media | z500: 6,5 (6,4 a 6,7) y 8,3 (8,0 a 8,6) días; t850: 5,9 y 7,4; t2m: 5,8 y 7,3; u10: 5,1 y 6,3 | ídem, `horizon_days`; figura `horizonte.png` |
| Mejora de RMSE de la media frente al pronóstico único de la etapa 2 | z500: 2,3% (1,9 a 2,6) a 1 d, 0,8% (0,1 a 1,5) a 3 d, 7,3% (6,5 a 8,0) a 5 d, 21% (20 a 22) a 10 d; t2m: 1,0%, 0,7%, 6,4% (5,8 a 6,9) y 21% (20 a 22); u10: 0,9%, 1,9%, 9,6% (9,1 a 10) y 22% (21 a 23) | bootstrap pareado sobre los dos `por_inicio.npz` |
| Mejora de RMSE de la media frente al control | z500: 7,7% a 1 d, 21% (20 a 22) a 5 d, 31% (30 a 31) a 10 d; t2m: 2,0%, 16% (15 a 16) y 26% (25 a 27); u10: 4,6%, 21% (21 a 22) y 30% (29 a 30) | ídem, `mean_gain_pct` |
| Dispersión sobre RMSE de la media, z500 | 6 h: 1,62 (1,61 a 1,64); 1 d: 0,88; 3 d: 0,75 (0,74 a 0,76); 5 d: 0,81 (0,80 a 0,82); 10 d: 0,97 (0,96 a 0,99) | ídem, `spread_skill` |
| Dispersión sobre RMSE de la media, t2m | 6 h: 1,61 (1,60 a 1,63); 1 d: 1,02 (1,01 a 1,03); 3 d: 0,74; 5 d: 0,75 (0,74 a 0,76); 10 d: 0,92 (0,90 a 0,93) | ídem |
| Área ROC de `t2m > p90`, global | 1 d: 0,94; 5 d: 0,85; 10 d: 0,74 | `runs/evaluacion/eventos.csv` |
| Área ROC de `t2m > p90`, Sudamérica | 1 d: 0,92; 5 d: 0,81; 10 d: 0,71 | ídem |
| Brier skill score de `t2m > p90`, global y Sudamérica | 1 d: 0,54 y 0,40; 5 d: 0,28 y 0,16; 10 d: 0,12 y 0,021 | ídem, contra la climatología de 1990-2017 |
| El mismo Brier skill score contra la frecuencia observada en 2020 | 1 d: 0,52 y 0,39; 5 d: 0,25 y 0,14; 10 d: 0,076 y −0,002 (en Sudamérica ya no hay habilidad) | ídem, `1 − brier / uncertainty` |
| Frecuencia observada de `t2m > p90` en 2020, global y Sudamérica | 0,18 y 0,15 | ídem, columna `base_rate` a 1 día |
| CRPS de z500 a 5 días por estrategia, frente a `ci` | `ruido`: 0,3% mejor (−0,4 a 1,0); `mc_dropout`: 3,0% peor (2,4 a 3,6); `ci+ruido`: 5,0% mejor (4,4 a 5,7) | `runs/comparacion_ci_calibrada/comparacion.json`, `ci` con escala 0,5 y `ci+ruido` con 0,3, intervalo pareado, 30 miembros, una inicialización cada 3 días |
| Dispersión sobre RMSE a 5 días por estrategia, z500 | `ci`: 0,88; `ruido`: 0,68; `mc_dropout`: 0,69; `ci+ruido`: 0,81 | ídem |

**Cómo se eligió `ic_scale`.** `calibrate_ensemble.py` corre 2019 (120 inicializaciones, 5 días, 30 miembros) con 0,1, 0,2, 0,3 y 0,5, y se queda con la que maximiza la mejora media de CRPS frente a 0,5, promediada sobre z500, t850, t2m y u10 y sobre todos los plazos de 6 h a 5 días. Ganó 0,3 con una mejora media de apenas 0,55%: gana mucho en las primeras horas (hasta 22% en t2m a 6 h) y pierde alrededor de 3% entre 3 y 5 días en z500, t850 y u10. Por variable, solo t2m prefiere 0,3 con claridad (+3,3%); z500 y u10 prefieren 0,5 (−0,7% y −0,8% con 0,3). Como el promedio pesa igual cada paso de 6 horas, el criterio favorece los plazos cortos. Un criterio que pese más los plazos largos probablemente elegiría 0,5, que en 2019 dejaba la dispersión sobre RMSE en 0,97 a 5 días. Cambiar el criterio es una decisión a tomar mirando solo 2019, nunca 2020.

**La referencia `ci` se calibra aparte.** Hasta diciembre `ci` usaba la escala 0,3 elegida para `ci+ruido`, que a ella sola la deja muy subdispersa (0,59 a 5 días), y así `ci+ruido` parecía 17% mejor. Con el mismo criterio y el mismo 2019, probando 0,3, 0,5, 0,7, 1,0 y 1,4 sin ruido del modelo, `ci` elige 0,5 y la ventaja en 2020 baja a 5,0%. El criterio promedia todos los plazos: mirando solo los 5 días de 2019, `ci` preferiría 0,7 (4,9% mejor que 0,5 en z500) y `ci+ruido` preferiría 0,5 (3,2% mejor que 0,3), con lo que la ventaja en 2019 quedaría en 3,7%. Resultados en `runs/calibracion_ci/`.

**Contra qué pronóstico único se compara.** El control es el miembro sin perturbar de la red final. La última etapa, que ajusta con CRPS, mejora el ensamble pero empeora ese pronóstico suelto: en 2020, la red de la etapa 2 (`stage2_rollout4.pt`) tiene 5,6% menos error que el control en z500 a 1 día, 15% menos a 5 días y 12% menos a 10. A 6 horas es al revés (4,0% más). Por eso los README usan la red de la etapa 2 como pronóstico único. En t850 a 1 día le gana incluso a la media del ensamble (0,7%). Las figuras `skill.png`, `scorecard.png` y `horizonte.png` siguen mostrando el control.

**Otro año: 2021.** Con todo fijo, 178 inicializaciones de 2021 dan un RMSE de z500 de la media de 82,0, 249, 440 y 707 a 1, 3, 5 y 10 días (en 2020: 82,9, 256, 446 y 701), un horizonte útil de 8,1 días (8,3 en 2020) y una dispersión sobre RMSE a 5 días de 0,83 en z500 y 0,75 en t2m (0,81 y 0,75). El área ROC global de `t2m > p90` es 0,95, 0,86 y 0,75 a 1, 5 y 10 días. La frecuencia global de `t2m > p90`, con todas las horas de cada año, es 0,13 en 2018, 0,18 en 2019, 0,18 en 2020 y 0,15 en 2021. Resultados en `runs/evaluacion_2021/`.

**Qué cambió respecto de los números de noviembre.** Aquellos promediaban el RMSE de cada inicialización (convención de WeatherBench 1), usaban un ACC centrado, una climatología sin interpolar, `ic_scale` 0,5 elegido a mano, 181 inicializaciones y 5 días, y no tenían intervalos. El cambio de convención por sí solo sube el RMSE de z500 de la media a 5 días de 443 a 446 con los mismos pronósticos. El resto de la diferencia con el 433 de noviembre (443 contra 433 con la misma convención) viene, casi seguro, de `ic_scale` 0,3: con menos perturbación inicial la media del ensamble suaviza un poco menos. No se separó del cambio de 181 a 178 inicializaciones. `resumen_resultados.py` deja en `runs/resumen/resumen.md` estas tablas y las del README armadas con sus intervalos.

### Contra WeatherBench 1, a la misma resolución

Los valores publicados son de [Rasp y Thuerey (2021)](https://arxiv.org/abs/2008.08626), tabla 1: RMSE ponderado por latitud y promediado sobre pronósticos, a 5,625°, sobre 2017-2018. Los de este proyecto son sobre 2020, así que la comparación es orientativa. El pronóstico único es el de la etapa 2, y el control y la media son los de la red final. Los tres van con la misma convención (`det_rmse_por_inicio` y `mean_rmse_por_inicio`); la persistencia y la climatología propias van con la raíz después de promediar, que para ellas cambia menos del 1%.

| Modelo | z500 a 3 días | z500 a 5 días | t2m a 5 días |
|---|---|---|---|
| Persistencia, publicada | 936 | 1033 | 3,27 |
| Persistencia, este proyecto | 929 | 1026 | 2,89 |
| Climatología semanal, publicada | 816 | 816 | 3,19 |
| Climatología por mes y hora, este proyecto | 802 | 803 | 2,38 |
| IFS T42 | 489 | 743 | 3,69 |
| **Control, este proyecto** | **299** | **562** | **1,87** |
| ResNet continuo preentrenado con CMIP | 284 | 499 | 1,92 |
| **Pronóstico único, este proyecto** | **257** | **477** | **1,69** |
| IFS T63 | 268 | 463 | 2,44 |
| **Media del ensamble, este proyecto** | **255** | **443** | **1,58** |
| IFS operativo | 154 | 334 | 1,77 |

Que la persistencia y la climatología propias coincidan con las publicadas a menos del 2% en z500 indica que la métrica está bien implementada. La media de un ensamble no es comparable uno a uno con un pronóstico determinístico, porque promediar suaviza los campos y eso baja el RMSE.

### Caso de estudio: Buenos Aires, 17 de junio de 2020

`caso_ola_de_calor.py` busca la mayor anomalía de t2m de 2020 en el punto de grilla de Buenos Aires (−34,6°, −58,4°): 2020-06-17 12 UTC, 17,2 °C, 8,2 °C sobre la climatología de mes y hora. El umbral es el p90 de ese mes y hora (13,9 °C). Corre 50 miembros desde 1 a 7 días antes con la misma `ic_scale`.

| Días antes | P(t2m > p90) | Media | p10 a p90 del ensamble | Control |
|---|---|---|---|---|
| 7 | 0,24 | 12,3 | 9,8 a 14,6 | 14,6 |
| 5 | 0,82 | 14,7 | 13,1 a 15,8 | 15,1 |
| 3 | 1,00 | 15,6 | 14,8 a 16,1 | 16,1 |
| 1 | 1,00 | 15,7 | 15,2 a 16,4 | 15,8 |

La probabilidad del evento sube a tiempo, pero la amplitud queda corta: el valor observado está por encima del p90 del ensamble en todos los plazos. Es un caso elegido por ser el máximo, así que ilustra y no mide. Resultados en `runs/caso/caso.json`.

### AFNO contra SFNO

Misma red, mismos datos, mismas cuatro etapas y mismas épocas; solo cambia la mezcla global de cada bloque. La `ic_scale` de cada una se eligió con 2019 por separado (AFNO 0,3, SFNO 0,5). Mejora pareada de la SFNO frente a la AFNO sobre las mismas 178 inicializaciones de 2020 (negativo es peor), con intervalo bootstrap por bloques:

| Variable | 1 día | 3 días | 5 días | 10 días |
|---|---|---|---|---|
| RMSE de la media, z500 | −43% (−44 a −41) | −34% (−36 a −32) | −21% (−23 a −19) | −7,1% (−8,5 a −5,6) |
| RMSE de la media, t850 | −22% (−22 a −21) | −25% (−26 a −24) | −15% (−16 a −14) | −5,7% (−6,8 a −4,5) |
| RMSE de la media, t2m | −12% (−13 a −12) | −19% (−20 a −18) | −14% (−15 a −12) | −6,8% (−8,2 a −5,3) |
| RMSE de la media, u10 | −31% (−32 a −30) | −24% (−26 a −23) | −13% (−15 a −12) | −4,4% (−5,2 a −3,6) |
| RMSE de la media en los polos, z500 | −47% (−49 a −45) | −34% (−37 a −30) | −20% (−23 a −17) | −7,2% (−9,2 a −5,0) |

En números: RMSE de z500 de la media 118 contra 83 a 1 día, 540 contra 446 a 5 días y 751 contra 701 a 10 días.

<p align="center"><img src="docs/img/afno_sfno_latitudes.png" alt="Error de la media del ensamble según la latitud para la AFNO y la SFNO, en z500 y t2m, a 1, 5 y 10 días" width="900"></p>

La SFNO es peor en todas las variables, plazos y latitudes, y la diferencia se achica con el plazo porque a 10 días las dos se acercan a la climatología. La hipótesis de que la AFNO pierde en los polos por la FFT periódica no se confirmó: en los casquetes la SFNO es todavía peor. Lo que no está probado es por qué. Candidatos sin verificar: la transformada esférica trabaja sobre los 16 × 32 tokens después de los parches de 2 × 2, una grilla muy chica para los armónicos; la tasa de aprendizaje y las épocas son las de la AFNO, sin ajustar para la SFNO; y una sola semilla de cada una. Resultados en `runs/arquitecturas/`.

### Tres entrenamientos de la misma red

La AFNO se entrenó dos veces más con otras semillas (1 y 2), con la misma configuración y la misma `ic_scale`, y se evaluó sobre las mismas 178 inicializaciones de 2020. Diferencia entre la semilla con más y con menos RMSE de la media:

| Variable | 1 día | 3 días | 5 días | 10 días |
|---|---|---|---|---|
| z500 | 0,9% | 0,4% | 0,5% | 0,9% |
| t850 | 1,0% | 1,0% | 0,6% | 0,4% |
| t2m | 1,9% | 1,5% | 1,4% | 1,1% |
| u10 | 1,2% | 1,0% | 0,3% | 0,3% |

En esos cuatro plazos, contando también el CRPS, la mayor diferencia es de 1,9%. Son tres semillas: alcanza para ver que los resultados no dependen de una corrida con suerte, no para estimar bien la variación.

**Las tres redes juntas.** Repartir los 50 miembros entre las tres redes baja el error en todas las variables y plazos. Mejora pareada del RMSE de la media frente a la semilla 0, con intervalo bootstrap por bloques:

| Variable | 1 día | 3 días | 5 días | 10 días |
|---|---|---|---|---|
| z500 | 6,5% (6,1 a 6,9) | 5,1% (4,5 a 5,7) | 3,9% (3,4 a 4,5) | 1,4% (0,7 a 2,0) |
| t850 | 4,1% (3,9 a 4,3) | 4,9% (4,5 a 5,2) | 4,1% (3,6 a 4,5) | 1,3% (0,9 a 1,8) |
| t2m | 5,3% (5,1 a 5,6) | 5,9% (5,5 a 6,3) | 5,3% (4,7 a 5,8) | 1,9% (1,1 a 2,5) |
| u10 | 4,8% (4,6 a 5,0) | 4,4% (4,0 a 4,7) | 3,2% (2,8 a 3,7) | 1,0% (0,7 a 1,4) |

También achica la falta de dispersión: en z500 a 5 días la relación entre dispersión y error pasa de 0,81 a 0,90. Los números del README siguen siendo los de una sola red (semilla 0). Resultados en `runs/semillas/`.

<p align="center"><img src="docs/img/tres_semillas.png" alt="Error de la media, CRPS y relación entre dispersión y error según el plazo para las tres semillas y para las tres redes juntas: las tres semillas quedan casi superpuestas y las tres redes juntas tienen menos error" width="900"></p>

## Reproducirlo

```bash
python scripts/download_era5.py --out data/era5_64x32 --start 1990 --end 2021
python scripts/compute_stats.py --data data/era5_64x32 --start 1990-01-01 --end 2017-12-31T18
python scripts/train.py --config configs/principal.yaml
python scripts/evaluate.py --checkpoints runs/afno/best.pt --start 2020-01-01 --end 2020-12-31T18 --steps 40 --members 50 --ic-scale 0.3 --out runs/evaluacion
python scripts/compare_ensembles.py --checkpoints runs/afno/best.pt --start 2020-01-01 --end 2020-12-31T18 --every 12 --members 30 --ic-scale 0.3 --out runs/comparacion
python scripts/calibrate_ensemble.py --checkpoints runs/afno/best.pt --start 2019-01-01 --end 2019-12-31T18 --every 12 --members 30 --out runs/calibracion
python scripts/calibrate_ensemble.py --checkpoints runs/afno/best.pt --start 2019-01-01 --end 2019-12-31T18 --every 12 --members 30 --no-model-noise --scales 0.3 0.5 0.7 1.0 1.4 --out runs/calibracion_ci
python scripts/compare_ensembles.py --checkpoints runs/afno/best.pt --start 2020-01-01 --end 2020-12-31T18 --every 12 --members 30 --ic-scale 0.3 --ci-scale 0.5 --out runs/comparacion_ci_calibrada
python scripts/evaluate.py --checkpoints runs/afno/stage2_rollout4.pt --start 2020-01-01 --end 2020-12-31T18 --steps 40 --members 2 --ic-scale 0.3 --no-events --out runs/evaluacion_control_etapa2
python scripts/evaluate.py --checkpoints runs/afno/best.pt --start 2021-01-01 --end 2021-12-31T18 --steps 40 --members 50 --ic-scale 0.3 --out runs/evaluacion_2021
python scripts/forecast.py --checkpoints runs/afno/best.pt --init 2020-12-28T00 --steps 40 --members 50 --ic-scale 0.3 --out runs/pronostico
python scripts/viewer.py --checkpoints runs/afno/best.pt --init 2020-12-28T00 --members 20 --ic-scale 0.3 --out docs/index.html --data-file visor.bin
python scripts/caso_ola_de_calor.py --checkpoints runs/afno/best.pt --start 2020-01-01 --end 2020-12-31T18 --days 7 --members 50 --ic-scale 0.3 --out runs/caso
python scripts/resumen_resultados.py --runs runs --out runs/resumen/resumen.md
```

La SFNO se entrena y se compara con la AFNO así:

```bash
python scripts/train.py --config configs/sfno.yaml
python scripts/evaluate.py --checkpoints runs/sfno/best.pt --start 2020-01-01 --end 2020-12-31T18 --steps 40 --members 50 --ic-scale 0.5 --out runs/evaluacion_sfno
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
| Bajar ERA5 1990-2021, unos 7 GB | `scripts/download_era5.py` | ~2,5 h |
| Estadísticas y climatología | `scripts/compute_stats.py` | minutos |
| Entrenar las 4 etapas | `scripts/train.py --config configs/principal.yaml` | ~6 h |
| Evaluar 2020 a 10 días con 50 miembros | `scripts/evaluate.py` | ~17 min |
| Comparar las 4 estrategias de ensamble | `scripts/compare_ensembles.py` | ~15 min |
| Barrer la perturbación inicial sobre 2019 | `scripts/calibrate_ensemble.py` | ~30 min |
| Scorecard desde un `metrics.json` | `scripts/scorecard.py` | segundos |
| Pronóstico y pluma para un punto | `scripts/forecast.py` | segundos |
| Armar el visor | `scripts/viewer.py` | segundos |
| Rearmar el visor sin correr el modelo | `scripts/viewer.py --rebuild docs/index.html --out docs/index.html --data-file visor.bin` | segundos |
| Comparar evaluaciones de varios modelos | `scripts/comparar_modelos.py` | segundos |
| Juntar los números y armar los bloques para pegar | `scripts/resumen_resultados.py` | segundos |
| Todo, desde la descarga, en Windows | `entrenar_todo.bat` | una noche |
| Solo las mediciones y el visor, en Windows | `medir_todo.bat` | ~35 min |
| Dos semillas más, evaluadas en 2020, en Windows | `entrenar_semillas.bat` | ~10 h 30 (9,6 de entrenamiento) |
| Entrenar la SFNO, calibrarla, evaluarla y compararla con la AFNO, en Windows | `entrenar_sfno.bat` | ~4 h (3,4 de entrenamiento) |
| Que la PC no se suspenda mientras corre | `mantener_despierta.bat` | lo lanzan los demás |

Los tiempos de `medir_todo.bat`, `entrenar_sfno.bat` y `entrenar_semillas.bat` son los medidos en diciembre de 2026. El entrenamiento retoma solo desde `runs/afno/state.pt` si se corta, y con `--until-stage N` frena al terminar una etapa. Los `.bat` saltean los pasos que ya terminaron.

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
tests/                    113 pruebas con pytest, también en CI sobre Ubuntu y Windows
*.bat                     entrenar_todo, medir_todo, entrenar_semillas, entrenar_sfno y mantener_despierta
```

## Limitaciones

- **Resolución de 5,625°.** No es comparable con IFS, GraphCast o FourCastNet a 0,25°. El paso siguiente es 1,5° (240×121).
- **Pocas semillas.** Con tres entrenamientos las métricas varían como mucho 1,9% (ver [Tres entrenamientos de la misma red](#tres-entrenamientos-de-la-misma-red)). La SFNO tiene una sola.
- **Dispersión mal repartida entre plazos.** Con `ic_scale` 0,3 el ensamble queda sobredisperso a 6 horas (1,6) y subdisperso entre 3 y 5 días (0,74 a 0,81). La perturbación inicial es igual para todos los canales, en unidades de la tendencia de 6 horas, y no respeta balances entre variables, así que un solo tamaño no arregla las dos puntas.
- **Climatología y umbrales por mes y hora**, con 28 años. WeatherBench 2 usa día del año y hora con suavizado, sobre 1990-2019.
- **FFT plana sobre una grilla de latitud y longitud.** Los polos quedan tratados como un borde periódico más. La SFNO de `configs/sfno.yaml` lo evita, pero entrenada igual que la AFNO quedó peor en todos lados, también en los polos (ver [AFNO contra SFNO](#afno-contra-sfno)).
- **Sin precipitación** y con evaluación contra ERA5, que es un reanálisis.
- **Sin pesos publicados.** Reproducir el visor exige entrenar.

## Créditos

- Datos: [ERA5](https://cds.climate.copernicus.eu/) de Copernicus y ECMWF, a través de [WeatherBench 2](https://sites.research.google/weatherbench/) ([Rasp et al., 2024](https://arxiv.org/abs/2308.15560)).
- Costas del visor: [Natural Earth](https://www.naturalearthdata.com/).
- AFNO: [Guibas et al., 2021](https://arxiv.org/abs/2111.13587). FourCastNet: [Pathak et al., 2022](https://arxiv.org/abs/2202.11214). SFNO: [Bonev et al., 2023](https://arxiv.org/abs/2306.03838).
- CRPS justo: [Ferro, 2014](https://doi.org/10.1002/qj.2270).
- Baselines a 5,625°: [Rasp et al., 2020](https://arxiv.org/abs/2002.00469) y [Rasp y Thuerey, 2021](https://arxiv.org/abs/2008.08626).
