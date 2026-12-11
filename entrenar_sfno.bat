@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
call scripts\buscar_python.bat
if not defined PY (pause & exit /b 1)
"%PY%" -m pytest -q || (pause & exit /b 1)
if not exist runs mkdir runs
if not exist runs\afno\best.pt (
  echo Falta runs\afno\best.pt: primero hay que correr entrenar_todo.bat
  pause
  exit /b 1
)
if exist runs\listo_sfno.txt del runs\listo_sfno.txt
start "Manteniendo la PC despierta" /min cmd /c mantener_despierta.bat --hasta runs\listo_sfno.txt --horas 16
title 1/6 Entrenando la SFNO
if not exist runs\sfno\listo_v3.txt (
  "%PY%" scripts\train.py --config configs\sfno.yaml || (pause & exit /b 1)
  echo listo> runs\sfno\listo_v3.txt
)
title 2/6 Calibrando la perturbacion inicial de la AFNO con 2019
if not exist runs\calibracion\listo_v3.txt (
  "%PY%" scripts\calibrate_ensemble.py --checkpoints runs\afno\best.pt --data data\era5_64x32 --start 2019-01-01 --end 2019-12-31T18 --every 12 --members 30 --out runs\calibracion || (pause & exit /b 1)
  echo listo> runs\calibracion\listo_v3.txt
)
set ESCALA=0.5
if exist runs\calibracion\mejor_escala.txt set /p ESCALA=<runs\calibracion\mejor_escala.txt
title 3/6 Evaluando la AFNO en 2020 con el error por latitud
if not exist runs\evaluacion\por_latitud.npz (
  "%PY%" scripts\evaluate.py --checkpoints runs\afno\best.pt --data data\era5_64x32 --start 2020-01-01 --end 2020-12-31T18 --steps 40 --members 50 --ic-scale %ESCALA% --out runs\evaluacion || (pause & exit /b 1)
  echo listo> runs\evaluacion\listo_v3.txt
)
title 4/6 Calibrando la perturbacion inicial de la SFNO con 2019
if not exist runs\calibracion_sfno\listo_v3.txt (
  "%PY%" scripts\calibrate_ensemble.py --checkpoints runs\sfno\best.pt --data data\era5_64x32 --start 2019-01-01 --end 2019-12-31T18 --every 12 --members 30 --out runs\calibracion_sfno || (pause & exit /b 1)
  echo listo> runs\calibracion_sfno\listo_v3.txt
)
set ESCALA_SFNO=0.5
if exist runs\calibracion_sfno\mejor_escala.txt set /p ESCALA_SFNO=<runs\calibracion_sfno\mejor_escala.txt
title 5/6 Evaluando la SFNO en 2020 a 10 dias con 50 escenarios
if not exist runs\evaluacion_sfno\listo_v3.txt (
  "%PY%" scripts\evaluate.py --checkpoints runs\sfno\best.pt --data data\era5_64x32 --start 2020-01-01 --end 2020-12-31T18 --steps 40 --members 50 --ic-scale %ESCALA_SFNO% --out runs\evaluacion_sfno || (pause & exit /b 1)
  echo listo> runs\evaluacion_sfno\listo_v3.txt
)
title 6/6 Comparando la AFNO con la SFNO
if not exist runs\arquitecturas\listo_v3.txt (
  "%PY%" scripts\comparar_modelos.py --metrics runs\evaluacion\metrics.json runs\evaluacion_sfno\metrics.json --labels AFNO SFNO --title "Misma red, dos formas de mezclar el planeta" --out runs\arquitecturas || (pause & exit /b 1)
  echo listo> runs\arquitecturas\listo_v3.txt
)
echo listo> runs\listo_sfno.txt
title Todo terminado
pause
