<div align="center">

# 🌎 clima-ensambles

**A neural network that forecasts the weather for the whole planet and also tells you how much to trust its forecast.**

[![tests](https://github.com/francataldi/clima-ensambles/actions/workflows/tests.yml/badge.svg)](https://github.com/francataldi/clima-ensambles/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab)
![pytorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![data](https://img.shields.io/badge/data-ERA5%20%C2%B7%20WeatherBench%202-2a78d6)
![error](https://img.shields.io/badge/at%205%20days-23%25%20lower%20error%20with%2050%20futures-1baf7a)

### [▶ Try it in your browser](https://francataldi.github.io/clima-ensambles/)

<a href="https://francataldi.github.io/clima-ensambles/"><img src="docs/img/visor.jpg" alt="Forecast viewer: world map with the temperature uncertainty and, on the side, the 20 possible futures for Buenos Aires against what actually happened" width="900"></a>

<sub>Nothing to install. Click anywhere on the map to see the possible futures for that place next to what actually happened. The viewer is in Spanish.</sub>

[Leer en castellano](README.md)

</div>

---

## In 30 seconds

- 🧠 A neural network looked at **28 years of real weather** over the whole planet and learned how the atmosphere changes every 6 hours. Chaining those steps, it forecasts several days ahead.
- 🥊 **It beats the two easy bets by a wide margin.** At 1 day, for the height of the atmospheric waves, its error is **7 times smaller** than saying "tomorrow will be like today" (83 vs 577).
- 🎲 Instead of a single forecast, it computes **50 possible futures**. At 5 days, the average of the 50 has **23% less error** than a single forecast.
- 📏 **It knows how unsure it is.** Between 3 and 5 days, the spread of the 50 futures is 0.95 times the actual error: almost the ideal value of 1. On the first day it is still **too unsure**.
- 🔥 **It warns about unusual heat.** Given one place with extreme heat and one without, the model had given higher odds to the right one **93 times out of 100** at 1 day, and 84 at 5 days.
- 💻 Training took **about 6 hours**, no supercomputer needed.

> **What is measured and what is not.** All numbers come from 2020, a year the network never saw, and go up to 5 days. The viewer shows 10 days: days 6 to 10 have no published measurement yet.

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

The measurements are 181 five-day forecasts spread over 2020, with 50 futures each. The table shows the typical error of each forecast: lower is better.

### 1. It beats the two easy bets

The baselines are **persistence** (tomorrow will be like today) and **climatology** (the historical average for that date and time). Any forecast worth its salt has to beat both.

| What is forecast | Lead time | Average of the 50 futures | Single forecast | Persistence | Climatology |
|---|---|---|---|---|---|
| Height of the atmospheric waves (m²/s²) | 1 day | **83** | 90 | 577 | 809 |
| | 3 days | **251** | 299 | 924 | 810 |
| | 5 days | **433** | 562 | 1021 | 810 |
| Temperature at 2 m (°C) | 1 day | **0.74** | 0.74 | 1.71 | 2.51 |
| | 5 days | **1.55** | 1.88 | 2.87 | 2.51 |
| Wind at 10 m (m/s) | 1 day | **0.82** | 0.85 | 3.30 | 3.42 |
| | 5 days | **2.40** | 3.11 | 4.59 | 3.42 |

<p align="center"><img src="docs/img/skill.png" alt="Error by lead time of the single forecast and of the ensemble mean, against persistence and climatology, for four variables" width="900"></p>

**Why it matters:** at 5 days the forecast still has much less error than climatology, so it still carries information. These numbers do not have error bars yet: the next measurement adds them (see [TECNICO.md](TECNICO.md), in Spanish).

### 2. Fifty futures are worth more than one

The average of the 50 futures washes out the details that cannot be predicted and keeps what they all share. At 1 day there is hardly any difference, because the futures are still alike. At 5 days, the average has **23% less error** for the atmospheric waves and **18% less** for temperature.

<p align="center"><img src="docs/img/scorecard.png" alt="Colour table with the improvement over persistence and climatology, and of the ensemble mean over the single forecast, by variable and lead time" width="560"></p>

**Why it matters:** the advantage grows exactly where it is needed most, when the forecast becomes uncertain.

### 3. It knows how unsure it is, except at the start

A good set of futures spreads out as much as it errs. If it spreads less, it is overconfident; if it spreads more, it is underconfident. The measure is the ratio between the two, and the ideal is 1.

| Lead time | Spread of the futures ÷ error | Reading |
|---|---|---|
| 1 day | about 1.2 for the atmospheric waves and 1.5 for temperature | too unsure |
| 3 to 5 days | 0.95 | almost right |

In the first 6 hours the futures spread out more than twice as much as needed. A likely explanation is that the perturbation they start from is larger than the real uncertainty about the initial state, and that the difference fades over the days. There is already an experiment that tunes it on 2019, without touching the test year.

### 4. Uncertainty can be learned too

There are four ways of making different futures. They were compared on the same dates, using a score that rewards being right and also knowing how unsure to be (CRPS, lower is better).

| How the futures are made | Result at 5 days |
|---|---|
| Starting from slightly different points | the reference |
| The above **plus** a noise the network learned to use | **8% better** |
| Only the learned noise | futures too similar to each other (ratio 0.6 to 0.7) |
| Randomly switching off parts of the network | futures too similar to each other (ratio 0.6 to 0.7) |

<p align="center"><img src="docs/img/estrategias.png" alt="Comparison of four ensemble strategies by lead time: CRPS, improvement over initial conditions alone, and spread to error ratio" width="900"></p>

**Why it matters:** combining both sources of uncertainty, the starting point and the model itself, is better than either one alone.

### 5. It warns about unusual heat

"Unusual heat" is a temperature that, at that place, season and time of day, is exceeded only 1 time in 10. The model gives a probability: how many of the 50 futures exceed it.

| Where | At 1 day | At 5 days |
|---|---|---|
| Whole planet | 93 out of 100 | 84 out of 100 |
| South America | 91 out of 100 | 82 out of 100 |

<sub>How often, when comparing a case with extreme heat and one without, the model had given a higher probability to the right one. A coin flip gives 50.</sub>

<p align="center"><img src="docs/img/confiabilidad.png" alt="Reliability diagrams by region: forecast probability against observed frequency for events above the 90th percentile" width="800"></p>

**Why it matters:** an average is no use to decide whether to prepare for a heat wave. A probability is.

**A side finding.** The threshold was computed from 1990 to 2017. In 2020, that heat which should happen 10 times in 100 happened **18 times in 100** over the whole planet and 15 in 100 over South America. It fits a warming climate, although a single year is not enough to claim it: what was rare thirty years ago is not so rare anymore.

### 6. It lands close to published results at this resolution

The map the network uses is coarse: each point covers about 600 km. At that same resolution there are published results in the WeatherBench benchmark, computed the same way but over 2017 and 2018, so the comparison is indicative.

| Model (error in the atmospheric waves, m²/s²) | 3 days | 5 days |
|---|---|---|
| Low-resolution physics model (IFS T42) | 489 | 743 |
| **This project, single forecast** | **299** | **562** |
| Published neural network (ResNet by Rasp and Thuerey, 2021) | 284 | 499 |
| Medium-resolution physics model (IFS T63) | 268 | 463 |
| **This project, average of 50 futures** | **251** | **433** |
| The operational European physics model (IFS), the world reference | 154 | 334 |

<sub>Published values from [Rasp and Thuerey (2021)](https://arxiv.org/abs/2008.08626). The average of 50 futures is not directly comparable with a single forecast, because averaging smooths the map.</sub>

**Why it matters:** a few hours of training are enough to land in the range of the reference models at low resolution. It is far from the state of the art, which uses maps about 20 times finer.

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
- There is a single trained network. Training several is needed to know how much the numbers change from one to another.
- The network sees the planet as a flat map, with the North Pole stitched to the South Pole. A version that treats it as a sphere is already written but not trained yet: it has no numbers.

## For programmers

Architecture, formulas, measurements with their technical names and how to run everything: **[TECNICO.md](TECNICO.md)** (in Spanish; the code, commands and formulas read the same in any language).

The code is free to use under the [MIT license](LICENSE).

<div align="center"><sub>Made by <a href="https://www.linkedin.com/in/franco-cataldi-gagliardi-2347a9268">Franco Cataldi Gagliardi</a> · I also built <a href="https://github.com/francataldi/truco-senas">truco agents that invent their own signals</a></sub></div>
