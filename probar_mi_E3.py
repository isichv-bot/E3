# FIN443 - E3 Parte B: revise el contrato de su herramienta ANTES de entregar.
# Uso (desde la terminal o ejecutando el archivo, editando las 3 líneas de abajo):
#   python probar_mi_E3.py "<comando de su herramienta>" <carpeta_datos> <RUT>
# Ejemplo: python probar_mi_E3.py "python herramienta_E3.py" ../base_E3 21234567-8
# El script ejecuta su herramienta en una carpeta de salida NUEVA, mide el tiempo y revisa el formato y
# algunas propiedades que toda respuesta correcta cumple. Pasar estas pruebas NO garantiza cifras correctas.

from datetime import datetime
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time
import pandas as pd

ESP = [
    "N_DIAS", "RET_ACUM", "VAR_HIST", "ES_HIST", "VAR_NORMAL", "ES_NORMAL",
    "BT_INCUMPL_HIST", "KUPIEC_PVALOR", "CHRIST_PVALOR_CC", "BETA_MERCADO",
    "R_T", "Q_DIVIDENDOS", "SIGMA_HIST", "BS_PUT", "PUT_DELTA",
    "COLLAR_K_CALL", "VALOR_BONOS", "DURACION_MOD", "CONVEXIDAD",
    "CAMBIO_SHOCK_REAL", "T_CLASICO", "T_NW", "ALFA_ANUAL", "T_ALFA_NW",
    "GARCH_ALFA", "GARCH_BETA", "QLIKE_HIST", "QLIKE_EWMA", "QLIKE_GARCH",
    "MEJOR_MODELO",
]


def ok(cond: bool, msg: str) -> None:
    print(f"{'[OK]   ' if cond else '[FALLA]'} {msg}")


def main() -> int:
    if len(sys.argv) >= 4:
        cmd, datos, rut = sys.argv[1], sys.argv[2], sys.argv[3]
    else:  # para ejecutar directo sin argumentos: edite aquí
        datos = "base_E3" if Path("base_E3").is_dir() else "."
        cmd, rut = f'"{sys.executable}" herramienta_E3.py', "21377244-9"

    sal = Path(tempfile.gettempdir()) / f"salida_E3_{datetime.now().strftime('%H%M%S')}"
    full_cmd = shlex.split(cmd, posix=False) + [datos, rut, str(sal)]
    full_cmd = [arg.strip('"') for arg in full_cmd]

    t0 = time.perf_counter()
    proc = subprocess.run(full_cmd)
    seg = time.perf_counter() - t0

    ok(proc.returncode == 0, f"el comando termina sin error (código {proc.returncode})")
    ok(seg < 1800, f"tarda menos de 30 minutos ({seg:.0f} s)")

    f = sal / "resultados_E3.csv"
    ok(f.exists(), "escribe resultados_E3.csv en la carpeta de salida")
    if not f.exists():
        return 1

    try:
        x = pd.read_csv(f)
    except Exception:
        x = None

    ok(x is not None and list(x.columns) == ["metrica", "valor"], "columnas: metrica,valor")
    if x is None or list(x.columns) != ["metrica", "valor"]:
        return 1

    ok(list(x["metrica"]) == ESP, "las 30 métricas, con esos nombres y en ese orden")

    vals = pd.to_numeric(x["valor"], errors="coerce")
    s = pd.Series(vals.values, index=x["metrica"])

    is_finite_all = bool(
        s.reindex(ESP).notna().all()
        and s.reindex(ESP).map(lambda z: pd.notna(z) and abs(float(z)) != float("inf")).all()
    )
    ok(is_finite_all, "todos los valores son números (punto decimal, sin %, sin NA)")
    if not is_finite_all:
        return 1

    p = lambda n: float(s[n])
    ok(p("ES_HIST") >= p("VAR_HIST") and p("ES_NORMAL") >= p("VAR_NORMAL"), "ES >= VaR")
    ok(0 < p("VAR_HIST") < 0.2, "VAR_HIST positivo y en fracción (no en %)")
    ok(0 <= p("KUPIEC_PVALOR") <= 1 and 0 <= p("CHRIST_PVALOR_CC") <= 1, "valores p entre 0 y 1")
    ok(-0.05 < p("R_T") < 0.2, "R_T en fracción")
    ok(p("BS_PUT") > 0 and -1 < p("PUT_DELTA") < 0, "put positiva con delta entre -1 y 0")
    ok(p("COLLAR_K_CALL") > 100, "strike de la call del collar sobre S0 = 100")
    ok(
        p("DURACION_MOD") > 0 and p("CONVEXIDAD") > 0 and p("CAMBIO_SHOCK_REAL") < 0,
        "duración y convexidad positivas; un alza de tasas hace perder",
    )
    ok(p("GARCH_ALFA") + p("GARCH_BETA") < 1, "GARCH estacionario (alfa + beta < 1)")

    q = [p("QLIKE_HIST"), p("QLIKE_EWMA"), p("QLIKE_GARCH")]
    mejor_idx = q.index(min(q)) + 1
    ok(p("MEJOR_MODELO") == mejor_idx, "MEJOR_MODELO = el de menor QLIKE")

    print(f"\nSalida en: {sal}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
