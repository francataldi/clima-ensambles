@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
call scripts\buscar_python.bat
if not defined PY (pause & exit /b 1)
"%PY%" -m pytest -q || (pause & exit /b 1)
if not exist runs mkdir runs
if exist runs\listo.txt del runs\listo.txt
start "Manteniendo la PC despierta" /min cmd /c mantener_despierta.bat --hasta runs\listo.txt --horas 24
title 1/11 Bajando ERA5 de WeatherBench 2
"%PY%" scripts\download_era5.py --out data\era5_64x32 --start 1990 --end 2022 || (pause & exit /b 1)
title 2/11 Calculando estadisticas y climatologia
if not exist data\era5_64x32\climatology.npy (
  "%PY%" scripts\compute_stats.py --data data\era5_64x32 --start 1990-01-01 --end 2017-12-31T18 || (pause & exit /b 1)
)
title 3/11 Entrenando la red
"%PY%" scripts\train.py --config configs\principal.yaml || (pause & exit /b 1)
title 4/11 Calibrando la perturbacion inicial con 2019
if not exist runs\calibracion\listo_v3.txt (
  "%PY%" scripts\calibrate_ensemble.py --checkpoints runs\afno\best.pt --data data\era5_64x32 --start 2019-01-01 --end 2019-12-31T18 --every 12 --members 30 --out runs\calibracion || (pause & exit /b 1)
  echo listo> runs\calibracion\listo_v3.txt
)
set ESCALA=0.5
if exist runs\calibracion\mejor_escala.txt set /p ESCALA=<runs\calibracion\mejor_escala.txt
title 5/11 Evaluando 2020 a 10 dias con 50 escenarios
if not exist runs\evaluacion\listo_v3.txt (
  "%PY%" scripts\evaluate.py --checkpoints runs\afno\best.pt --data data\era5_64x32 --start 2020-01-01 --end 2020-12-31T18 --steps 40 --members 50 --ic-scale %ESCALA% --out runs\evaluacion || (pause & exit /b 1)
  echo listo> runs\evaluacion\listo_v3.txt
)
title 6/11 Comparando estrategias de ensamble
if not exist runs\comparacion\listo_v3.txt (
  "%PY%" scripts\compare_ensembles.py --checkpoints runs\afno\best.pt --data data\era5_64x32 --start 2020-01-01 --end 2020-12-31T18 --every 12 --members 30 --ic-scale %ESCALA% --out runs\comparacion || (pause & exit /b 1)
  echo listo> runs\comparacion\listo_v3.txt
)
title 7/11 Caso de estudio: calor en Buenos Aires
if not exist runs\caso\listo_v3.txt (
  "%PY%" scripts\caso_ola_de_calor.py --checkpoints runs\afno\best.pt --data data\era5_64x32 --start 2020-01-01 --end 2020-12-31T18 --days 7 --members 50 --ic-scale %ESCALA% --out runs\caso || (pause & exit /b 1)
  echo listo> runs\caso\listo_v3.txt
)
title 8/11 Pronostico para Buenos Aires
if not exist runs\pronostico\listo_v3.txt (
  "%PY%" scripts\forecast.py --checkpoints runs\afno\best.pt --data data\era5_64x32 --init 2020-12-28T00 --steps 40 --members 50 --ic-scale %ESCALA% --out runs\pronostico || (pause & exit /b 1)
  echo listo> runs\pronostico\listo_v3.txt
)
title 9/11 Armando el visor
if not exist runs\visor\listo_v3.txt (
  "%PY%" scripts\viewer.py --checkpoints runs\afno\best.pt --data data\era5_64x32 --init 2020-12-28T00 --members 20 --ic-scale %ESCALA% --out runs\visor\visor.html || (pause & exit /b 1)
  echo listo> runs\visor\listo_v3.txt
)
title 10/11 Armando el visor para publicar
if not exist runs\visor\web\listo_v3.txt (
  "%PY%" scripts\viewer.py --rebuild runs\visor\visor.html --data-file visor.bin --out runs\visor\web\index.html || (pause & exit /b 1)
  echo listo> runs\visor\web\listo_v3.txt
)
title 11/11 Juntando los numeros para el README
if not exist runs\resumen\listo_v3.txt (
  "%PY%" scripts\resumen_resultados.py --runs runs --out runs\resumen\resumen.md || (pause & exit /b 1)
  echo listo> runs\resumen\listo_v3.txt
)
echo listo> runs\listo.txt
title Todo terminado
pause
