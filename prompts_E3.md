# Registro de prompts, respuestas y verificaciones

Este registro resume las solicitudes principales y vincula cada respuesta de IA con una comprobación observable. Las pruebas de formato y consistencia no certifican por sí solas todas las fórmulas financieras.

## 1. Integrar la entrega individual E3

**Solicitud:** Ayudar a completar E3 Parte B usando el enunciado y seleccionar la cartera del RUT `21377244-9`.

**Respuesta de IA:** Se preparó la integración D4/D5/D6, la selección de cartera y la salida con las 30 métricas en el orden exigido.

**Verificación:** `python probar_mi_E3.py` terminó con código 0 para ese RUT en 15 segundos. El verificador confirmó `resultados_E3.csv`, sus columnas, las 30 métricas y varias restricciones de formato y rango. Esto no es una verificación independiente de las fórmulas financieras.

## 2. Resolver errores al ejecutar `calculos_d4.py`, `calculos_d5.py` y `calculos_d6.py`

**Solicitud:** Corregir errores por falta de `cartera.csv` y explicar qué programa ejecutar.

**Respuesta de IA:** Los tres archivos son módulos internos. La herramienta principal selecciona la cartera y crea los archivos temporales que necesitan los módulos; por eso el comando de entrada es `herramienta_E3.py`, no cada módulo por separado.

**Verificación:** En una estructura temporal limpia ejecuté el comando documentado con una copia de los datos. Terminó en 14,2 segundos, produjo 30 métricas y los cuatro diagnósticos; los hashes de los CSV de entrada no cambiaron.

## 3. Hacer reproducible el comando y la ubicación de salida

**Solicitud:** Aclarar el orden de ejecución, evitar que la salida se mezcle con los datos y corregir el ejemplo de argumentos requeridos.

**Respuesta de IA:** El CLI exige tres argumentos —carpeta de datos, RUT y carpeta de salida—, sin valores predeterminados. La salida se ubica fuera de la carpeta de datos.

**Verificación:** Ejecutar `python herramienta_E3.py` sin argumentos devuelve código 2 e indica los tres argumentos requeridos. El comando `python herramienta_E3.py base_E3 "21377244-9" salida` se probó en una estructura limpia y produjo todos los archivos esperados en `salida`.

## 4. Eliminar dependencias no incluidas en la base y una ruta obsoleta

**Solicitud:** Se reportó una dependencia de `metricas_E3.csv`, aunque no está entre los insumos enumerados, y un fallback de D4 a una carpeta `E1` que no corresponde a E3.

**Respuesta de IA:** Se fijó el orden de las métricas en el integrador, se eliminó la lectura de `metricas_E3.csv` y se retiró el fallback a `E1`; D4 usa `salidas_de_bolsa.csv` desde la carpeta de datos indicada.

**Verificación:** La prueba en estructura limpia excluyó deliberadamente `metricas_E3.csv` y aun así generó las 30 métricas. Revisé el código: no queda referencia a `E1` en los módulos Python y el insumo D4 requerido es `salidas_de_bolsa.csv`.

## 5. Revisar cifras y límites de la interpretación

**Solicitud:** Evaluar las observaciones sobre backtest VaR, sensibilidad de bonos, diagnóstico GARCH y diferencia de fechas entre D4 y D6.

**Respuesta de IA:** Se contrastaron duración y convexidad con el repricing del shock de tasas, se revisaron residuos estandarizados al cuadrado con Ljung–Box y se compararon las fechas de inicio. También se recalcularon Kupiec y Christoffersen a partir de `backtest_D4.csv`.

**Verificación y alcance:** El repricing directo ante +100 pb fue −5,8673%; la aproximación duración más convexidad fue −5,8521%. Ljung–Box sobre residuos GARCH al cuadrado dio p=0,941 a 10 rezagos y p=0,998 a 20; esto no prueba que el modelo sea correcto. D4 empieza el 2015-06-01 (2.616 observaciones) y D6 el 2016-01-04 (2.463: 1.752 dentro de muestra y 711 fuera). Los p-valores de Kupiec/Christoffersen recalculados desde el propio backtest son solo una comprobación de consistencia aritmética interna, no evidencia independiente de que el backtest o el modelo sean correctos.

## 6. Confirmar la grilla de estimación GARCH

**Solicitud:** Confirmar si el alfa estimado en el límite inferior proviene de la grilla indicada en el enunciado D6.

**Respuesta de IA:** El enunciado prescribe alfa de 0,01 a 0,30 y beta de 0,50 a 0,98, ambos en pasos de 0,01, excluyendo pares cuya suma sea ≥ 0,995. El código recorre esos mismos valores; alfa=0,01 es el mejor valor dentro de la grilla prescrita, no una falla de ejecución.

**Verificación:** Contrasté la regla del enunciado D6 con los bucles de `calculos_d6.py`: `range(1, 31)` para alfa, `range(50, 99)` para beta, y la exclusión cuando su suma es ≥ 0,995.
