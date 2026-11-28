@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
call scripts\buscar_python.bat
if not defined PY (pause & exit /b 1)
"%PY%" -m pytest -q || (pause & exit /b 1)
if not exist runs mkdir runs
if exist runs\listo_semillas.txt del runs\listo_semillas.txt
start "Manteniendo la PC despierta" /min cmd /c mantener_despierta.bat --hasta runs\listo_semillas.txt --horas 20
title 1/6 Entrenando la red con la semilla 1
if not exist runs\afno_seed1\listo_v3.txt (
  "%PY%" scripts\train.py --config configs\principal.yaml --seeds 1 || (pause & exit /b 1)
  echo listo> runs\afno_seed1\listo_v3.txt
)
title 2/6 Entrenando la red con la semilla 2
if not exist runs\afno_seed2\listo_v3.txt (
  "%PY%" scripts\train.py --config configs\principal.yaml --seeds 2 || (pause & exit /b 1)
  echo listo> runs\afno_seed2\listo_v3.txt
)
set ESCALA=0.5
if exist runs\calibracion\mejor_escala.txt set /p ESCALA=<runs\calibracion\mejor_escala.txt
title 3/6 Evaluando la semilla 1
if not exist runs\evaluacion_semilla1\listo_v3.txt (
  "%PY%" scripts\evaluate.py --checkpoints runs\afno_seed1\best.pt --data data\era5_64x32 --start 2020-01-01 --end 2020-12-31T18 --steps 40 --members 50 --ic-scale %ESCALA% --out runs\evaluacion_semilla1 || (pause & exit /b 1)
  echo listo> runs\evaluacion_semilla1\listo_v3.txt
)
title 4/6 Evaluando la semilla 2
if not exist runs\evaluacion_semilla2\listo_v3.txt (
  "%PY%" scripts\evaluate.py --checkpoints runs\afno_seed2\best.pt --data data\era5_64x32 --start 2020-01-01 --end 2020-12-31T18 --steps 40 --members 50 --ic-scale %ESCALA% --out runs\evaluacion_semilla2 || (pause & exit /b 1)
  echo listo> runs\evaluacion_semilla2\listo_v3.txt
)
title 5/6 Evaluando el ensamble de las tres redes
if not exist runs\evaluacion_tres_redes\listo_v3.txt (
  "%PY%" scripts\evaluate.py --checkpoints runs\afno\best.pt runs\afno_seed1\best.pt runs\afno_seed2\best.pt --data data\era5_64x32 --start 2020-01-01 --end 2020-12-31T18 --steps 40 --members 50 --ic-scale %ESCALA% --out runs\evaluacion_tres_redes || (pause & exit /b 1)
  echo listo> runs\evaluacion_tres_redes\listo_v3.txt
)
title 6/6 Comparando las tres redes
if not exist runs\semillas\listo_v3.txt (
  "%PY%" scripts\comparar_modelos.py --metrics runs\evaluacion\metrics.json runs\evaluacion_semilla1\metrics.json runs\evaluacion_semilla2\metrics.json runs\evaluacion_tres_redes\metrics.json --labels "semilla 0" "semilla 1" "semilla 2" "tres redes" --title "Tres entrenamientos de la misma red" --out runs\semillas || (pause & exit /b 1)
  echo listo> runs\semillas\listo_v3.txt
)
echo listo> runs\listo_semillas.txt
title Todo terminado
pause
