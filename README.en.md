<div align="center">

# 🌎 clima-ensambles

**A neural network that forecasts the weather for the whole planet and also tells you how much to trust its forecast.**

[![tests](https://github.com/francataldi/clima-ensambles/actions/workflows/tests.yml/badge.svg)](https://github.com/francataldi/clima-ensambles/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab)
![pytorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![data](https://img.shields.io/badge/data-ERA5%20%C2%B7%20WeatherBench%202-2a78d6)
![error](https://img.shields.io/badge/at%2010%20days-21%25%20lower%20error%20with%2050%20futures-1baf7a)

### [▶ Try it in your browser](https://francataldi.github.io/clima-ensambles/)

<a href="https://francataldi.github.io/clima-ensambles/"><img src="docs/img/visor.jpg" alt="Forecast viewer: world map with the temperature uncertainty and, on the side, the 20 possible futures for Buenos Aires against what actually happened" width="900"></a>

<sub>Nothing to install. Click anywhere on the map to see the possible futures for that place next to what actually happened. The viewer is in Spanish.</sub>

[Leer en castellano](README.md)

</div>

---

## In 30 seconds

- 🧠 A neural network looked at **28 years of real weather** over the whole planet and learned how the atmosphere changes every 6 hours. Chaining those steps, it forecasts several days ahead.
- 🥊 **It beats the two easy bets by a wide margin.** At 1 day, for the height of the atmospheric waves, its error is **7 times smaller** than saying "tomorrow will be like today" (83 vs 579).
- 🎲 Instead of a single forecast, it computes **50 possible futures**. At 10 days, the average of the 50 has **21% less error** than this project's best single forecast (between 20% and 22%), and 7% less at 5 days.
- ⏳ **It is useful for about 8 days.** The average of the 50 stays useful for the atmospheric waves up to **8.3 days** (between 8.0 and 8.6); a single forecast, up to 7.3.
- 📏 **It knows how unsure it is, though not always exactly.** In the first hours it is too unsure, and between 3 and 5 days slightly too sure: the futures spread 0.75 to 0.8 times the actual error (the ideal is 1).
- 🔥 **It warns about unusual heat.** Given one place with extreme heat and one without, the model had given higher odds to the right one **94 times out of 100** at 1 day, 85 at 5 days and 74 at 10 days.
- 💻 Training took **about 6 hours**, no supercomputer needed.

> **What is measured.** All numbers come from 2020, a year the network never saw: 178 ten-day forecasts, with 50 futures each. The margin of each number goes in brackets (95% interval, computed by resampling stretches of about 10 consecutive days). The only thing chosen by looking at data, how much to perturb the start, was chosen on 2019. The measurement of the 50 futures was then repeated on 2021, another year the network never saw, with almost the same results.

## If you have never heard of machine learning

Imagine someone who looks at the sky every day for 28 years and writes down how it was and how it looked 6 hours later. Over time they start to guess: "when the wind comes like this and the pressure drops here, in 6 hours this happens". Nobody taught them physics. They learned from seeing many examples.

A neural network does that with numbers. It makes a guess, compares it with what happened, corrects itself a little, and repeats millions of times.

```mermaid
flowchart LR
    A["The weather at one moment<br/>(temperature, wind, pressure…)"] --> B["The network guesses<br/>the weather in 6 hours"]
    B --> C["It is compared with<br/>what actually happened"]
    C --> D["It adjusts a little<br/>to make a smaller error"]
    D --> A
```

To forecast several days, the network uses its own answer as the starting point of the next step: 6 hours, 12, 18 and so on.

**Why 50 futures?** The atmosphere is chaotic: a tiny difference today can move a storm somewhere else in 5 days. Since the current state of the atmosphere is never known exactly, the model starts 50 times from slightly different points. If the 50 futures look alike, the forecast is reliable. If they spread out in every direction, take it with a grain of salt.

## What we found

The measurements are 178 ten-day forecasts spread over 2020, one every two days, with 50 futures each. The table shows the typical error of each forecast: lower is better. The margin goes in brackets: the range where the number would reasonably fall if measured on another similar year.

> **Why some numbers changed slightly from the previous version.** Two reasons, and neither is that the model got worse. First, the typical error is now computed as in WeatherBench 2: the squared errors of the whole year are averaged and the square root is taken only at the end. Before, the root was taken forecast by forecast, which gives slightly lower values (443 instead of 446 at 5 days, with the same forecasts). Second, how much the start of the 50 futures is perturbed is now chosen on 2019 and went down from 0.5 to 0.3, which changes the average of the 50 a little.
>
> **And two comparisons flattered us.** The "single forecast" was the final network with its randomness switched off, but the last tuning step, which teaches it to be unsure, makes its single forecasts worse. It is now compared with the network from before that step, which is stronger: the advantage of the 50 futures at 5 days went down from 21% to 7%. And in [section 4](#4-uncertainty-can-be-learned-too) the reference did not have its own perturbation size: once given one, the advantage went down from 17% to 5%.

### 1. It beats the two easy bets

The baselines are **persistence** (tomorrow will be like today) and **climatology** (the historical average for that date and time). Any forecast worth its salt has to beat both.

| What is forecast | Lead time | Average of the 50 futures | Single forecast | Persistence | Climatology |
|---|---|---|---|---|---|
| Height of the atmospheric waves (m²/s²) | 1 day | **83** (between 82 and 84) | 85 (between 84 and 86) | 579 | 803 |
| | 3 days | **256** (between 251 and 262) | 258 (between 253 and 264) | 929 | 802 |
| | 5 days | **446** (between 434 and 456) | 480 (between 468 and 493) | 1026 | 803 |
| | 10 days | **701** (between 684 and 719) | 886 (between 861 and 912) | 1104 | 802 |
| Temperature at 2 m (°C) | 1 day | **0.73** (between 0.71 and 0.74) | 0.73 (between 0.72 and 0.74) | 1.71 | 2.38 |
| | 5 days | **1.59** (between 1.55 and 1.63) | 1.69 (between 1.66 and 1.73) | 2.89 | 2.38 |
| | 10 days | **2.16** (between 2.09 and 2.22) | 2.72 (between 2.64 and 2.81) | 3.17 | 2.39 |
| Wind at 10 m (m/s) | 1 day | **0.81** (between 0.81 and 0.82) | 0.82 (between 0.81 and 0.83) | 3.31 | 3.41 |
| | 5 days | **2.45** (between 2.41 and 2.49) | 2.72 (between 2.67 and 2.76) | 4.60 | 3.42 |
| | 10 days | **3.21** (between 3.17 and 3.26) | 4.12 (between 4.05 and 4.18) | 4.79 | 3.42 |

<p align="center"><img src="docs/img/skill.png" alt="Error by lead time of the single forecast and of the ensemble mean, against persistence and climatology, for four variables" width="900"></p>

<sub>In the figures of this section and the next one, the single forecast is the final network's, which is weaker than the one in the table.</sub>

**Why it matters:** at 5 days the forecast still has much less error than climatology, so it still carries information. At 10 days a single forecast already has more error than climatology for all three variables (886 vs 802 for the atmospheric waves); the average of the 50 still beats it in all three (701 vs 802).

### 2. Fifty futures are worth more than one

The average of the 50 futures washes out the details that cannot be predicted and keeps what they all share. Up to 3 days there is hardly any difference, because the futures are still alike. At 5 days, the average has **7% less error** for the atmospheric waves (between 6% and 8%) and **6% less** for temperature (between 6% and 7%). At 10 days, **21% less** for both.

<p align="center"><img src="docs/img/scorecard.png" alt="Colour table with the improvement over persistence and climatology, and of the ensemble mean over the single forecast, by variable and lead time" width="560"></p>

How long is it useful? A standard way to say it is to count the days during which the forecast map still resembles the real one (anomaly correlation above 0.6).

| What is forecast | Single forecast | Average of the 50 |
|---|---|---|
| Atmospheric waves | 7.3 days (between 7.1 and 7.4) | **8.3 days** (between 8.0 and 8.6) |
| Temperature at 1.5 km | 6.5 days (between 6.4 and 6.7) | **7.4 days** (between 7.2 and 7.6) |
| Temperature at 2 m | 6.4 days (between 6.3 and 6.6) | **7.3 days** (between 6.9 and 7.5) |
| Wind at 10 m | 5.6 days (between 5.5 and 5.7) | **6.3 days** (between 6.1 and 6.4) |

<p align="center"><img src="docs/img/horizonte.png" alt="Anomaly correlation by lead time for persistence, single forecast and ensemble mean, with the day each one drops below 0.6" width="900"></p>

**Why it matters:** the advantage grows exactly where it is needed most, when the forecast becomes uncertain. Averaging the 50 adds about one day of useful forecast.

### 3. It knows how unsure it is, though not always exactly

A good set of futures spreads out as much as it errs. If it spreads less, it is overconfident; if it spreads more, it is underconfident. The measure is the ratio between the two, and the ideal is 1.

| Lead time | Atmospheric waves | Temperature at 2 m | Reading |
|---|---|---|---|
| 6 hours | 1.62 (between 1.61 and 1.64) | 1.61 (between 1.60 and 1.63) | too unsure |
| 1 day | 0.88 (between 0.87 and 0.88) | 1.02 (between 1.01 and 1.03) | almost right |
| 3 days | 0.75 (between 0.74 and 0.76) | 0.74 (between 0.73 and 0.74) | too sure |
| 5 days | 0.81 (between 0.80 and 0.82) | 0.75 (between 0.74 and 0.76) | too sure |
| 10 days | 0.97 (between 0.96 and 0.99) | 0.92 (between 0.90 and 0.93) | almost right |

How much to perturb the start was chosen on 2019, trying four sizes and keeping the one with the best average score across four variables and all lead times. A smaller start than before won (0.3 instead of 0.5), because it improves the first hours a lot (up to 22% for temperature at 6 hours). The price is that between 3 and 5 days the score is 3% worse and the futures spread less than needed. No start perturbation fixes both ends at once: on 2019, 0.5 was right at 5 days (0.97) but too unsure on the first day (1.2).

<p align="center"><img src="docs/img/calibracion.png" alt="How much to perturb the start, measured on 2019: score and spread to error ratio for four perturbation sizes" width="900"></p>

### 4. Uncertainty can be learned too

There are four ways of making different futures. They were compared on the same dates of 2020, using a score that rewards being right and also knowing how unsure to be (CRPS, lower is better). The ratio is the one from the previous section: the ideal is 1. Each way that perturbs the start uses the size that did best for it on 2019: 0.5 on its own and 0.3 when the noise is added.

| How the futures are made | Result at 5 days |
|---|---|
| Starting from slightly different points | the reference; ratio 0.88 |
| Only the learned noise | a tie (between 0.4% worse and 1% better); ratio 0.68 |
| Randomly switching off parts of the network | 3% worse (between 2% and 4%); ratio 0.69 |
| Different starting points **plus** the learned noise | **5% better** (between 4% and 6%); ratio 0.81 |

<p align="center"><img src="docs/img/estrategias.png" alt="Comparison of four ensemble strategies by lead time: CRPS, improvement over initial conditions alone, and spread to error ratio" width="900"></p>

**Why it matters:** combining both sources of uncertainty, the starting point and the model itself, is better than either one alone. The advantage is small, but it holds for all four variables (4% to 5% at 5 days).

### 5. It warns about unusual heat

"Unusual heat" is a temperature that, at that place, season and time of day, is exceeded only 1 time in 10. The model gives a probability: how many of the 50 futures exceed it.

| Where | At 1 day | At 5 days | At 10 days |
|---|---|---|---|
| Whole planet | 94 out of 100 | 85 out of 100 | 74 out of 100 |
| South America | 92 out of 100 | 81 out of 100 | 71 out of 100 |

<sub>How often, when comparing a case with extreme heat and one without, the model had given a higher probability to the right one. A coin flip gives 50.</sub>

<p align="center"><img src="docs/img/confiabilidad.png" alt="Reliability diagrams by region: forecast probability against observed frequency for events above the 90th percentile" width="800"></p>

**Why it matters:** an average is no use to decide whether to prepare for a heat wave. A probability is.

**A side finding.** The threshold was computed from 1990 to 2017. In 2020, that heat which should happen 10 times in 100 happened **18 times in 100** over the whole planet and 15 in 100 over South America. It was not just that year: counting every hour, over the whole planet it happened 13 times in 100 in 2018, 18 in 2019, 18 in 2020 and 15 in 2021. It fits a warming climate, although four years are still too few to claim it.

### 6. It lands close to published results at this resolution

The map the network uses is coarse: each point covers about 600 km. At that same resolution there are published results in the WeatherBench benchmark, over 2017 and 2018, so the comparison is indicative. To use the same arithmetic, this project's numbers here follow that paper's rule (the root taken forecast by forecast), which is why they are not identical to the table above.

| Model (error in the atmospheric waves, m²/s²) | 3 days | 5 days |
|---|---|---|
| Low-resolution physics model (IFS T42) | 489 | 743 |
| Published neural network (ResNet by Rasp and Thuerey, 2021) | 284 | 499 |
| **This project, single forecast** | **257** | **477** |
| Medium-resolution physics model (IFS T63) | 268 | 463 |
| **This project, average of 50 futures** | **255** | **443** |
| The operational European physics model (IFS), the world reference | 154 | 334 |

<sub>Published values from [Rasp and Thuerey (2021)](https://arxiv.org/abs/2008.08626). The average of 50 futures is not directly comparable with a single forecast, because averaging smooths the map.</sub>

**Why it matters:** a few hours of training are enough to land in the range of the reference models at low resolution. It is far from the state of the art, which uses maps about 20 times finer.

### 7. A case: the June 2020 heat in Buenos Aires

The most unusual moment of 2020 at the Buenos Aires point of the map was 17 June at 9 in the morning: 17.2 °C in the middle of winter, about 8 degrees above normal for that date and time. The "unusual heat" threshold there was 13.9 °C. How far ahead did the model see it coming?

| Days before | Chance of exceeding the threshold | Forecast temperature (average) | Likely range (8 out of 10 futures) |
|---|---|---|---|
| 7 | 24% | 12.3 °C | 9.8 to 14.6 °C |
| 6 | 22% | 12.9 °C | 10.9 to 15.2 °C |
| 5 | **82%** | 14.7 °C | 13.1 to 15.8 °C |
| 4 | 94% | 15.0 °C | 14.4 to 15.7 °C |
| 3 | 100% | 15.6 °C | 14.8 to 16.1 °C |
| 1 | 100% | 15.7 °C | 15.2 to 16.4 °C |

<p align="center"><img src="docs/img/caso_ola_de_calor.png" alt="Chance of unusual heat and forecast temperature for Buenos Aires on 17 June 2020, by how many days ahead the forecast started" width="760"></p>

**What it shows:** a week ahead it already gave more than twice the usual chance (24% vs 10%), and 5 days ahead the alarm was clear (82%). What it missed is how much: even one day ahead, almost all the futures stayed below the real 17.2 °C. It warned that unusual heat was coming but fell short on the magnitude, which is typical of such a coarse map. It is a single case, picked because it was the most extreme of the year: good for telling a story, not for measuring.

<details>
<summary><b>More figures: Buenos Aires and the temperature animation</b></summary>

<p align="center"><img src="docs/img/buenos_aires_t2m.png" alt="The 50 futures of the temperature in Buenos Aires from 28 December 2020, against what happened" width="760"></p>
<p align="center"><img src="docs/img/t2m_ensamble.gif" alt="Animation of the forecast temperature and its uncertainty over the whole planet" width="640"></p>

</details>

## How to use the viewer

1. Open [the viewer](https://francataldi.github.io/clima-ensambles/). It shows a forecast starting on 28 December 2020.
2. In **Qué mirar** (what to look at) you pick the variable: temperature, wind, pressure and others aloft.
3. In **Mostrar** (show) you pick what the map displays:

| Option | What it shows |
|---|---|
| Un escenario | A single possible future. The arrows move from one to the next. |
| Promedio | The average of all the futures: the most likely forecast. |
| Incertidumbre | Where the futures agree (light) and where they spread out (dark). |
| Lo que pasó | The real weather at that moment, for comparison. |
| Cuánto erró | The difference between the average and what happened. |
| Extremos | The chance of exceeding what is usual for that season. |

4. Click **anywhere on the map** and the futures for that place appear on the right, with a black line for what happened.
5. The play button moves forward in time, and **Forma** (shape) switches between a flat map and a globe.

## Glossary

| Term | In plain words | In this project |
|---|---|---|
| **Neural network** | A program that learns from examples instead of following hand-written rules. | Learns how the atmosphere changes in 6 hours. |
| **Training** | Showing it examples and letting it correct itself. | 28 years of weather, 1990 to 2017. |
| **Test year** | Data the network never saw, to measure it fairly. | All of 2020. |
| **Ensemble** | Running the forecast many times from slightly different starts. | 50 runs, each one a "possible future". |
| **Spread** | How different the futures are from each other. It is the forecast's uncertainty. | Compared with the actual error. |
| **Persistence** | The bet "tomorrow like today". | First baseline to beat. |
| **Climatology** | The bet "the usual for this date". | Second baseline to beat. |
| **ERA5** | The best reconstruction of the real weather, hour by hour. | What the network learns from and is measured against. |
| **Atmospheric waves (z500)** | The height at which pressure halves, about 5.5 km up. Its waves show where fronts and storms are heading. | The classic variable to compare forecasts. It is measured in m²/s²: divided by 9.8 it gives metres, so an error of 83 is about 8.5 metres of height. |
| **RMSE** | The typical error, in the units of what is measured. | The numbers in the tables. |
| **CRPS** | An error score for probabilistic forecasts: rewards being right and knowing how unsure to be. | To compare ways of building the futures. |
| **90th percentile** | The value exceeded only 1 time in 10. | Defines "unusual heat". |
| **Resolution** | The size of each point on the map. | 5.6 degrees, about 600 km. |

## Limitations

- The map is coarse: it captures fronts and large heat waves, not the rain over one neighbourhood.
- It does not forecast rain.
- It is measured against ERA5, which is a reconstruction and not a direct thermometer reading.
- The numbers on this page come from a single network. We trained it two more times and the errors change by at most 1.9%. Using all three together lowers the error at 5 days by 3% to 5% depending on the variable ([details, in Spanish](TECNICO.md#tres-entrenamientos-de-la-misma-red)).
- The network sees the planet as a flat map, with the North Pole stitched to the South Pole. A version that treats it as a sphere was trained with the same recipe and came out worse everywhere, poles included (21% more error at 5 days for the atmospheric waves). Whether that is the idea or the recipe is still open: nothing was tuned for it. The numbers are in [TECNICO.md](TECNICO.md#afno-contra-sfno).

## For programmers

Architecture, formulas, measurements with their technical names and how to run everything: **[TECNICO.md](TECNICO.md)** (in Spanish; the code, commands and formulas read the same in any language).

The code is free to use under the [MIT license](LICENSE).

<div align="center"><sub>Made by <a href="https://www.linkedin.com/in/franco-cataldi-gagliardi-2347a9268">Franco Cataldi Gagliardi</a> · I also built <a href="https://github.com/francataldi/truco-senas">truco agents that invent their own signals</a></sub></div>
