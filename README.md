<div align="center">

# 🌎 clima-ensambles

**Una red neuronal que pronostica el clima de todo el planeta y, además, avisa cuánto confiar en su pronóstico.**

[![tests](https://github.com/francataldi/clima-ensambles/actions/workflows/tests.yml/badge.svg)](https://github.com/francataldi/clima-ensambles/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab)
![pytorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![datos](https://img.shields.io/badge/datos-ERA5%20%C2%B7%20WeatherBench%202-2a78d6)
![error](https://img.shields.io/badge/a%2010%20d%C3%ADas-21%25%20menos%20error%20con%2050%20futuros-1baf7a)

### [▶ Probalo en el navegador](https://francataldi.github.io/clima-ensambles/)

<a href="https://francataldi.github.io/clima-ensambles/"><img src="docs/img/visor.jpg" alt="Visor del pronóstico: mapa del mundo con la incertidumbre de la temperatura y, al costado, los 20 futuros posibles para Buenos Aires contra lo que pasó de verdad" width="900"></a>

<sub>No hay que instalar nada. Tocá cualquier punto del mapa y ves los futuros posibles para ese lugar, al lado de lo que pasó de verdad.</sub>

[Read in English](README.en.md)

</div>

---

## En 30 segundos

- 🧠 Una red neuronal miró **28 años de clima real** de todo el planeta y aprendió cómo cambia la atmósfera cada 6 horas. Encadenando esos pasos, pronostica varios días.
- 🥊 **Le gana por mucho a las dos apuestas fáciles.** A 1 día, en la altura de las ondas de la atmósfera, se equivoca **7 veces menos** que decir "mañana va a estar igual que hoy" (83 contra 579).
- 🎲 En vez de un solo pronóstico, calcula **50 futuros posibles**. A 10 días, el promedio de los 50 se equivoca un **21% menos** que el mejor pronóstico único de este proyecto (entre 20% y 22%), y a 5 días un 7% menos.
- ⏳ **Sirve más o menos 8 días.** El promedio de los 50 sigue siendo útil en las ondas de la atmósfera hasta los **8,3 días** (entre 8,0 y 8,6); un pronóstico único, hasta los 7,3.
- 📏 **Sabe cuánto duda, pero no siempre justo.** En las primeras horas duda de más, y entre los 3 y los 5 días duda un poco de menos: los futuros se abren 0,75 a 0,8 veces lo que de verdad se equivoca (el ideal es 1).
- 🔥 **Avisa el calor fuera de lo común.** Si se toma un lugar donde hizo calor extremo y otro donde no, a 1 día el modelo le había dado más chances al correcto **94 de cada 100 veces**, a 5 días 85 y a 10 días 74.
- 💻 Todo se entrenó en **unas 6 horas**, sin supercomputadoras.

> **Qué está medido.** Todos los números salen de 2020, un año que la red nunca vio: 178 pronósticos de 10 días, con 50 futuros cada uno. Entre paréntesis va el margen de cada número (intervalo del 95%, calculado remuestreando tramos de unos 10 días seguidos). Lo único que se eligió mirando datos, cuánto perturbar el arranque, se eligió con 2019. Después se repitió la medición de los 50 futuros con 2021, otro año que la red nunca vio, y dio casi lo mismo.

## Si nunca oíste hablar de aprendizaje automático

Imaginá a alguien que mira el cielo todos los días durante 28 años y anota cómo estaba y cómo quedó 6 horas después. Con el tiempo empieza a adivinar: "cuando el viento viene así y la presión baja acá, en 6 horas pasa esto". Nadie le explicó física. Aprendió de ver muchos ejemplos.

Una red neuronal hace eso con números. Prueba adivinar, compara con lo que pasó, se corrige un poquito, y repite millones de veces.

```mermaid
flowchart LR
    A["El clima de un momento<br/>(temperatura, viento, presión…)"] --> B["La red adivina<br/>cómo va a estar en 6 horas"]
    B --> C["Se compara con<br/>lo que pasó de verdad"]
    C --> D["Se ajusta un poquito<br/>para errar menos"]
    D --> A
```

Para pronosticar varios días, la red usa su propia respuesta como punto de partida del paso siguiente: 6 horas, 12, 18 y así.

**¿Y por qué 50 futuros?** La atmósfera es caótica: una diferencia mínima hoy puede ser una tormenta corrida de lugar en 5 días. Como nunca se sabe con exactitud cómo está el clima ahora, el modelo arranca 50 veces desde puntos apenas distintos. Si los 50 futuros se parecen, el pronóstico es confiable. Si se abren para todos lados, conviene tomarlo con pinzas.

## Qué descubrimos

Las mediciones son 178 pronósticos de 10 días repartidos a lo largo de 2020, uno cada dos días, con 50 futuros cada uno. La tabla muestra el error típico de cada pronóstico: cuanto más bajo, mejor. Entre paréntesis va el margen: el rango donde razonablemente caería el número si se midiera con otro año parecido.

> **Por qué algunos números cambiaron un poco desde la versión anterior.** Son dos cosas, y ninguna es que el modelo empeoró. Primero, el error típico ahora se calcula como en WeatherBench 2: se promedian los errores al cuadrado de todo el año y recién al final se saca la raíz. Antes se sacaba la raíz pronóstico por pronóstico, y esa cuenta da un poco más bajo (443 en vez de 446 a 5 días, con los mismos pronósticos). Segundo, cuánto se perturba el arranque de los 50 futuros ahora se eligió con 2019 y bajó de 0,5 a 0,3, lo que cambia un poco al promedio de los 50.
>
> **Y dos comparaciones nos favorecían de más.** El "pronóstico único" era la red final con el azar apagado, pero el último ajuste, que le enseña a dudar, empeora sus pronósticos sueltos. Ahora se compara contra la red de antes de ese ajuste, que es más fuerte: la ventaja de los 50 futuros a 5 días bajó de 21% a 7%. Y en la [sección 4](#4-la-duda-también-se-aprende) la referencia no tenía su propio tamaño de perturbación: al dárselo, la ventaja bajó de 17% a 5%.

### 1. Le gana a las dos apuestas fáciles

Las varas son **"igual que hoy"** (mañana va a estar como hoy) y **"lo normal"** (el promedio histórico para esa fecha y hora). Cualquier pronóstico que valga la pena tiene que ganarles a las dos.

| Qué se pronostica | Plazo | Promedio de los 50 futuros | Un solo pronóstico | "Igual que hoy" | "Lo normal" |
|---|---|---|---|---|---|
| Altura de las ondas de la atmósfera (m²/s²) | 1 día | **83** (entre 82 y 84) | 85 (entre 84 y 86) | 579 | 803 |
| | 3 días | **256** (entre 251 y 262) | 258 (entre 253 y 264) | 929 | 802 |
| | 5 días | **446** (entre 434 y 456) | 480 (entre 468 y 493) | 1026 | 803 |
| | 10 días | **701** (entre 684 y 719) | 886 (entre 861 y 912) | 1104 | 802 |
| Temperatura a 2 m (°C) | 1 día | **0,73** (entre 0,71 y 0,74) | 0,73 (entre 0,72 y 0,74) | 1,71 | 2,38 |
| | 5 días | **1,59** (entre 1,55 y 1,63) | 1,69 (entre 1,66 y 1,73) | 2,89 | 2,38 |
| | 10 días | **2,16** (entre 2,09 y 2,22) | 2,72 (entre 2,64 y 2,81) | 3,17 | 2,39 |
| Viento a 10 m (m/s) | 1 día | **0,81** (entre 0,81 y 0,82) | 0,82 (entre 0,81 y 0,83) | 3,31 | 3,41 |
| | 5 días | **2,45** (entre 2,41 y 2,49) | 2,72 (entre 2,67 y 2,76) | 4,60 | 3,42 |
| | 10 días | **3,21** (entre 3,17 y 3,26) | 4,12 (entre 4,05 y 4,18) | 4,79 | 3,42 |

<p align="center"><img src="docs/img/skill.png" alt="Error por plazo del pronóstico único y del promedio del ensamble, contra persistencia y climatología, para cuatro variables" width="900"></p>

<sub>En las figuras de esta sección y de la siguiente, el pronóstico único es el de la red final, que es más flojo que el de la tabla.</sub>

**Por qué importa:** a 5 días el pronóstico todavía se equivoca bastante menos que "lo normal", o sea que sigue aportando información. A 10 días el pronóstico único ya erra más que "lo normal" en las tres variables (886 contra 802 en las ondas de la atmósfera); el promedio de los 50 todavía le gana en las tres (701 contra 802).

### 2. Cincuenta futuros valen más que uno

El promedio de los 50 futuros borra los detalles que no se pueden predecir y se queda con lo que todos tienen en común. Hasta los 3 días casi no hay diferencia, porque los futuros todavía son parecidos. A 5 días, el promedio se equivoca un **7% menos** en las ondas de la atmósfera (entre 6% y 8%) y un **6% menos** en temperatura (entre 6% y 7%). A 10 días, un **21% menos** en las dos.

<p align="center"><img src="docs/img/scorecard.png" alt="Tabla de colores con la mejora del pronóstico frente a persistencia y climatología, y del promedio del ensamble frente al pronóstico único, por variable y plazo" width="560"></p>

¿Hasta cuándo sirve? Una forma estándar de decirlo es contar los días en que el mapa pronosticado todavía se parece al real (correlación de las anomalías mayor a 0,6).

| Qué se pronostica | Un solo pronóstico | Promedio de los 50 |
|---|---|---|
| Ondas de la atmósfera | 7,3 días (entre 7,1 y 7,4) | **8,3 días** (entre 8,0 y 8,6) |
| Temperatura a 1,5 km | 6,5 días (entre 6,4 y 6,7) | **7,4 días** (entre 7,2 y 7,6) |
| Temperatura a 2 m | 6,4 días (entre 6,3 y 6,6) | **7,3 días** (entre 6,9 y 7,5) |
| Viento a 10 m | 5,6 días (entre 5,5 y 5,7) | **6,3 días** (entre 6,1 y 6,4) |

<p align="center"><img src="docs/img/horizonte.png" alt="Correlación de anomalías por plazo para persistencia, pronóstico único y promedio del ensamble, con el día en que cada uno baja de 0,6" width="900"></p>

**Por qué importa:** la ventaja crece justo donde más hace falta, que es cuando el pronóstico se vuelve incierto. Promediar los 50 le suma cerca de un día de pronóstico útil.

### 3. Sabe cuánto duda, aunque no siempre justo

Un buen conjunto de futuros se abre tanto como se equivoca. Si se abre menos, es un sobrador; si se abre más, un inseguro. La medida es el cociente entre las dos cosas, y el ideal es 1.

| Plazo | Ondas de la atmósfera | Temperatura a 2 m | Lectura |
|---|---|---|---|
| 6 horas | 1,62 (entre 1,61 y 1,64) | 1,61 (entre 1,60 y 1,63) | duda de más |
| 1 día | 0,88 (entre 0,87 y 0,88) | 1,02 (entre 1,01 y 1,03) | casi justo |
| 3 días | 0,75 (entre 0,74 y 0,76) | 0,74 (entre 0,73 y 0,74) | duda de menos |
| 5 días | 0,81 (entre 0,80 y 0,82) | 0,75 (entre 0,74 y 0,76) | duda de menos |
| 10 días | 0,97 (entre 0,96 y 0,99) | 0,92 (entre 0,90 y 0,93) | casi justo |

Cuánto perturbar el arranque se eligió con 2019, probando cuatro tamaños y quedándose con el que mejor puntaje daba en promedio entre cuatro variables y todos los plazos. Ganó un arranque más chico que el de antes (0,3 en vez de 0,5), porque mejora mucho las primeras horas (hasta un 22% en temperatura a 6 horas). El precio es que entre los 3 y los 5 días el puntaje queda un 3% peor y los futuros se abren menos de lo que hace falta. Ninguna perturbación del arranque arregla las dos puntas a la vez: en 2019, la de 0,5 quedaba justa a 5 días (0,97) pero dudaba de más el primer día (1,2).

<p align="center"><img src="docs/img/calibracion.png" alt="Cuánto perturbar el arranque, medido con 2019: puntaje y cociente entre dispersión y error para cuatro tamaños de perturbación" width="900"></p>

### 4. La duda también se aprende

Hay cuatro maneras de fabricar futuros distintos. Se compararon con las mismas fechas de 2020, usando una medida que premia acertar y también saber cuánto dudar (CRPS, más bajo es mejor). El cociente es el de la sección anterior: el ideal es 1. Cada manera que perturba el arranque usa el tamaño que mejor le fue en 2019: 0,5 cuando va sola y 0,3 cuando se suma el ruido.

| Cómo se generan los futuros | Resultado a 5 días |
|---|---|
| Arrancar desde puntos apenas distintos | la referencia; cociente 0,88 |
| Solo el ruido aprendido | empata (entre 0,4% peor y 1% mejor); cociente 0,68 |
| Apagar partes de la red al azar | 3% peor (entre 2% y 4%); cociente 0,69 |
| Arrancar desde puntos distintos **más** el ruido aprendido | **5% mejor** (entre 4% y 6%); cociente 0,81 |

<p align="center"><img src="docs/img/estrategias.png" alt="Comparación de cuatro estrategias de ensamble por plazo: CRPS, mejora frente a solo condiciones iniciales y cociente entre dispersión y error" width="900"></p>

**Por qué importa:** combinar las dos fuentes de duda, la del arranque y la del propio modelo, es mejor que cualquiera de las dos sola. La ventaja es chica, pero se repite en las cuatro variables (entre 4% y 5% a 5 días).

### 5. Avisa el calor fuera de lo común

"Calor fuera de lo común" es una temperatura que en ese lugar, en esa época y a esa hora se supera solo 1 de cada 10 veces. El modelo da una probabilidad: cuántos de los 50 futuros la superan.

| Dónde | A 1 día | A 5 días | A 10 días |
|---|---|---|---|
| Todo el planeta | 94 de cada 100 | 85 de cada 100 | 74 de cada 100 |
| Sudamérica | 92 de cada 100 | 81 de cada 100 | 71 de cada 100 |

<sub>Cuántas veces, al comparar un caso con calor extremo y uno sin, el modelo le había dado más probabilidad al correcto. Tirar una moneda da 50.</sub>

<p align="center"><img src="docs/img/confiabilidad.png" alt="Diagramas de confiabilidad por región: probabilidad pronosticada contra frecuencia observada para eventos sobre el percentil 90" width="800"></p>

**Por qué importa:** un promedio no sirve para decidir si hay que prepararse para una ola de calor. Una probabilidad sí.

**Un dato que apareció de rebote.** El umbral se calculó con los años 1990 a 2017. En 2020, ese calor que tendría que pasar 10 de cada 100 veces pasó **18 de cada 100** en todo el planeta y 15 de cada 100 en Sudamérica. No fue solo ese año: contando todas las horas, en todo el planeta pasó 13 de cada 100 veces en 2018, 18 en 2019, 18 en 2020 y 15 en 2021. Encaja con un clima que se calienta, aunque cuatro años siguen siendo pocos para afirmarlo.

### 6. Queda cerca de lo publicado a esta resolución

El mapa que usa la red es grueso: cada punto cubre unos 600 km. A esa misma resolución hay resultados publicados en el benchmark WeatherBench, sobre 2017 y 2018, así que la comparación es orientativa. Para que la cuenta sea la misma, acá los números de este proyecto van con la regla de ese trabajo (la raíz pronóstico por pronóstico), por eso no son idénticos a los de la tabla de arriba.

| Modelo (error en las ondas de la atmósfera, m²/s²) | 3 días | 5 días |
|---|---|---|
| Modelo físico de baja resolución (IFS T42) | 489 | 743 |
| Red neuronal publicada (ResNet de Rasp y Thuerey, 2021) | 284 | 499 |
| **Este proyecto, un solo pronóstico** | **257** | **477** |
| Modelo físico de resolución media (IFS T63) | 268 | 463 |
| **Este proyecto, promedio de 50 futuros** | **255** | **443** |
| El modelo físico europeo en su versión operativa (IFS), la referencia mundial | 154 | 334 |

<sub>Los valores publicados son de [Rasp y Thuerey (2021)](https://arxiv.org/abs/2008.08626). El promedio de 50 futuros no se compara uno a uno con un pronóstico único, porque promediar suaviza el mapa.</sub>

**Por qué importa:** unas pocas horas de entrenamiento alcanzan para quedar en el rango de los modelos de referencia a baja resolución. Está lejos de los modelos de punta, que usan mapas unas 20 veces más finos.

### 7. Un caso: el calor de junio de 2020 en Buenos Aires

El día más fuera de lo común de 2020 en el punto del mapa de Buenos Aires fue el 17 de junio a las 9 de la mañana: 17,2 °C en pleno invierno, unos 8 grados más de lo normal para esa fecha y hora. El umbral de "calor fuera de lo común" ahí era 13,9 °C. ¿Con cuánta anticipación lo vio venir el modelo?

| Días antes | Chance de pasar el umbral | Temperatura que pronosticaba (promedio) | Rango probable (8 de cada 10 futuros) |
|---|---|---|---|
| 7 | 24% | 12,3 °C | 9,8 a 14,6 °C |
| 6 | 22% | 12,9 °C | 10,9 a 15,2 °C |
| 5 | **82%** | 14,7 °C | 13,1 a 15,8 °C |
| 4 | 94% | 15,0 °C | 14,4 a 15,7 °C |
| 3 | 100% | 15,6 °C | 14,8 a 16,1 °C |
| 1 | 100% | 15,7 °C | 15,2 a 16,4 °C |

<p align="center"><img src="docs/img/caso_ola_de_calor.png" alt="Chance de calor fuera de lo común y temperatura pronosticada para Buenos Aires el 17 de junio de 2020, según cuántos días antes arrancó el pronóstico" width="760"></p>

**Qué se ve:** a una semana ya daba más del doble de lo normal (24% contra 10%), y 5 días antes la alarma era clara (82%). Lo que no acertó es cuánto: aun un día antes, casi todos los futuros quedaron por debajo de los 17,2 °C reales. Avisó que venía calor raro, pero se quedó corto en la magnitud, algo típico de un mapa tan grueso. Es un solo caso, elegido por ser el más extremo del año: sirve para contarlo, no para medir.

<details>
<summary><b>Más figuras: Buenos Aires y la animación de la temperatura</b></summary>

<p align="center"><img src="docs/img/buenos_aires_t2m.png" alt="Los 50 futuros de la temperatura en Buenos Aires desde el 28 de diciembre de 2020, contra lo que pasó" width="760"></p>
<p align="center"><img src="docs/img/t2m_ensamble.gif" alt="Animación de la temperatura pronosticada y de su incertidumbre en todo el planeta" width="640"></p>

</details>

## Cómo se usa el visor

1. Abrí [el visor](https://francataldi.github.io/clima-ensambles/). Muestra un pronóstico que arranca el 28 de diciembre de 2020.
2. En **Qué mirar** elegís la variable: temperatura, viento, presión y otras de altura.
3. En **Mostrar** elegís qué ver en el mapa:

| Opción | Qué muestra |
|---|---|
| Un escenario | Uno solo de los futuros posibles. Con las flechas pasás de uno a otro. |
| Promedio | El promedio de todos los futuros: el pronóstico más probable. |
| Incertidumbre | Dónde los futuros se parecen (claro) y dónde se abren (oscuro). |
| Lo que pasó | El clima real de ese momento, para comparar. |
| Cuánto erró | La diferencia entre el promedio y lo que pasó. |
| Extremos | La chance de superar lo habitual para esa época. |

4. Tocá **cualquier punto del mapa** y a la derecha aparecen los futuros para ese lugar, con la línea negra de lo que pasó.
5. Con el botón de reproducir avanzás en el tiempo, y en **Forma** cambiás entre mapa plano y globo.

## Glosario

| Término | Qué es, en criollo | En este proyecto |
|---|---|---|
| **Red neuronal** | Un programa que aprende de ejemplos en vez de seguir reglas escritas a mano. | Aprende cómo cambia la atmósfera en 6 horas. |
| **Entrenar** | Mostrarle ejemplos y dejar que se corrija sola. | 28 años de clima, de 1990 a 2017. |
| **Año de prueba** | Datos que la red nunca vio, para medirla sin trampa. | Todo 2020. |
| **Ensamble** | Correr el pronóstico muchas veces con arranques apenas distintos. | 50 corridas, cada una es un "futuro posible". |
| **Dispersión** | Cuánto se diferencian los futuros entre sí. Es la duda del pronóstico. | Se compara con el error real. |
| **Persistencia** | La apuesta "mañana igual que hoy". | Primera vara a superar. |
| **Climatología** | La apuesta "lo normal para esta fecha". | Segunda vara a superar. |
| **ERA5** | La mejor reconstrucción del clima real, hora por hora. | De ahí aprende la red y contra eso se la mide. |
| **Ondas de la atmósfera (z500)** | La altura a la que la presión baja a la mitad, a unos 5,5 km. Sus ondas marcan por dónde van los frentes y las tormentas. | Es la variable clásica para comparar pronósticos. Se mide en m²/s²: dividido por 9,8 da metros, así que un error de 83 son unos 8,5 metros de altura. |
| **RMSE** | El error típico, en las unidades de lo que se mide. | Los números de las tablas. |
| **CRPS** | Un error para pronósticos con probabilidades: premia acertar y saber cuánto dudar. | Para comparar formas de armar los futuros. |
| **Percentil 90** | El valor que se supera solo 1 de cada 10 veces. | Define "calor fuera de lo común". |
| **Resolución** | El tamaño de cada punto del mapa. | 5,6 grados, unos 600 km. |

## Qué le falta

- El mapa es grueso: sirve para ver frentes y olas de calor grandes, no la lluvia de un barrio.
- No pronostica lluvia.
- Se mide contra ERA5, que es una reconstrucción y no la lectura directa de un termómetro.
- Los números de esta página son de una sola red. La entrenamos dos veces más y los errores cambian como mucho 1,9%. Usar las tres juntas baja el error a 5 días entre 3% y 5% según la variable ([detalle](TECNICO.md#tres-entrenamientos-de-la-misma-red)).
- La red mira el planeta como un mapa plano, con el polo norte pegado al polo sur. Se entrenó una versión que lo trata como una esfera, con la misma receta, y salió peor en todos lados, también en los polos (un 21% más de error a 5 días en las ondas de la atmósfera). Falta saber si es la idea o la receta: no se le ajustó nada. Los números están en [TECNICO.md](TECNICO.md#afno-contra-sfno).

## Para quien programa

Arquitectura, fórmulas, mediciones con su nombre técnico y cómo correr todo: **[TECNICO.md](TECNICO.md)**.

El código se puede usar libremente bajo la [licencia MIT](LICENSE).

<div align="center"><sub>Hecho por <a href="https://www.linkedin.com/in/franco-cataldi-gagliardi-2347a9268">Franco Cataldi Gagliardi</a> · también hice <a href="https://github.com/francataldi/truco-senas">agentes de truco que inventan sus propias señas</a></sub></div>
