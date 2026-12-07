# Herramienta de riesgo E3

## Preguntas que responde

La herramienta ayuda a responder, para la cartera seleccionada por RUT:

- ¿Cuánto podría perder en un día y qué modelo de VaR tiene el mejor respaldo en el backtest?
- ¿Conviene cubrir la cartera con una put, con un collar o no cubrirla? ¿Cuánto perdería la cartera de bonos ante un alza paralela de 100 pb?
- ¿El retorno excedente es evidencia de habilidad o puede explicarse por azar y exposición al mercado? ¿Qué modelo pronostica mejor la volatilidad?

## Instalación

Requiere Python ≥ 3.11. Se probó con Python 3.11.9, NumPy 2.4.4 y pandas 3.0.3, fijados en `requirements.txt`. Desde la carpeta del proyecto:

```sh
python --version
python -m pip install -r requirements.txt
```

## Datos

Descomprima `base_E3.zip` en una carpeta llamada `base_E3`, junto a `herramienta_E3.py`. Debe contener estos archivos, con sus nombres y formatos originales:

- D4: `maestro_emisores.csv`, `precios_SCL.csv`, `precios_NYC.csv`, `tipo_cambio.csv`, `eventos_corporativos.csv`, `salidas_de_bolsa.csv`, `parametros_riesgo.csv`.
- D5: `tasas_mercado.csv`, `bonos_fondo.csv`, `parametros_D5.csv`.
- D6: `tbill_3m.csv`, `parametros_D6.csv`.
- Cartera: `carteras_E3.csv`.

El orden de las 30 métricas está definido en `herramienta_E3.py`; no se requiere `metricas_E3.csv`. No suba al repositorio `base_E3.zip` ni los CSV del curso. `.gitignore` excluye los CSV y las carpetas locales de datos y salida.

## Ejecución

Desde la carpeta del proyecto, el comando general es:

```sh
python herramienta_E3.py <carpeta_datos> <RUT> <carpeta_salida>
```

Ejemplo concreto, luego de descomprimir la base como se indica arriba:

```sh
python herramienta_E3.py base_E3 "21377244-9" salida
```

Este comando es ejecutable tal cual si siguió la estructura anterior. Use cualquier RUT presente en `carteras_E3.csv`; `carpeta_salida` debe ser distinta y estar fuera de `carpeta_datos`. La herramienta no tiene RUT ni rutas predeterminadas.

La carpeta de salida contiene `resultados_E3.csv` (columnas `metrica,valor`, en el orden exigido) y todos los CSV generados por los módulos: `riesgo.csv`, `calidad_datos.csv`, `backtest.csv`, `resultados_D5.csv`, `calidad_tasas.csv`, `resultados_D6.csv` y `calidad_D6.csv`. También incluye copias identificadas por desafío: `diagnostico_D4.csv`, `backtest_D4.csv`, `diagnostico_D5.csv` y `diagnostico_D6.csv`.

## Verificación realizada

- `python probar_mi_E3.py` pasó con el RUT `21377244-9` en 15 segundos. También ejecuté la herramienta con el RUT `21589005-8` en una copia limpia de los datos, sin `metricas_E3.csv`: generó 30 métricas en 15 segundos y no alteró los archivos de entrada. El archivo de verificación usado fue `probar_mi_E3.py`.
- Como comprobación de consistencia interna, recalculé desde `backtest_D4.csv` los p-valores de Kupiec y Christoffersen CC al 97,5%. VaR histórico: 70 excepciones en 2.316 días, Kupiec p=0,118741 y CC p=0,022035. GARCH: 60 excepciones, Kupiec p=0,781108 y CC p=0,548020. Coinciden con el diagnóstico exportado, pero esto no es una verificación independiente del backtest ni de sus fórmulas.
- Contrasté el shock de bonos con duración y convexidad. Para +100 pb, la duración sola aproxima −6,1867%; duración más convexidad aproxima −5,8521%; el repricing de la curva da −5,8673%.
- Revisé clustering remanente en los residuos estandarizados al cuadrado del GARCH D6 mediante Ljung–Box: p=0,941 a 10 rezagos y p=0,998 a 20. No se detectó autocorrelación significativa en esos rezagos; esto no prueba que el modelo sea correcto.
- D4 comienza el 2015-06-01 (2.616 observaciones) y D6 el 2016-01-04 (2.463: 1.752 dentro de muestra y 711 fuera). La diferencia se explica por las fechas de inicio distintas.

El verificador comprueba formato y propiedades básicas, pero no garantiza por sí solo que todas las cifras sean correctas. Use una carpeta de salida nueva para cada ejecución. Si los datos son inválidos, la herramienta se detiene antes de generar los archivos de resultados.

## Código y uso de IA

`calculos_d4.py`, `calculos_d5.py` y `calculos_d6.py` corresponden a los desafíos respectivos y parten de las pautas comentadas de D4, D5 y D6. La IA ayudó a integrar esos cálculos en `herramienta_E3.py`, seleccionar la cartera por RUT, fijar el orden de las métricas, manejar archivos temporales, redactar este LEEME y `prompts_E3.md`, y preparar un borrador del memo. Ejecuté las verificaciones descritas aquí y revisé las cifras y decisiones antes de la entrega.

## Limitaciones

- Los archivos deben conservar exactamente sus nombres, columnas, separadores y formatos esperados.
- La grilla GARCH implementada coincide con la especificada en el enunciado D6: alfa de 0,01 a 0,30 y beta de 0,50 a 0,98, en pasos de 0,01, excluyendo pares cuya suma sea ≥ 0,995. El alfa estimado fue 0,01, el menor valor permitido; es el óptimo dentro de esa grilla, no una estimación fuera de sus límites.
- La prueba de residuos al cuadrado solo revisa autocorrelación hasta 20 rezagos y no valida todos los supuestos del GARCH.
- Ante archivos faltantes o datos inválidos, el cálculo se detiene con un error. No se generan resultados nuevos para esa ejecución.
- Las estimaciones dependen de datos históricos y supuestos de modelo; no incorporan todos los costos, liquidez o cambios de régimen.
