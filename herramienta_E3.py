from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import ModuleType

import pandas as pd

sys.dont_write_bytecode = True


MODULE_FILES = {
    "D4": ("calculos_d4.py", "riesgo.csv"),
    "D5": ("calculos_d5.py", "resultados_D5.csv"),
    "D6": ("calculos_d6.py", "resultados_D6.csv"),
}
METRIC_ORDER = (
    ("D4", "N_DIAS"),
    ("D4", "RET_ACUM"),
    ("D4", "VAR_HIST"),
    ("D4", "ES_HIST"),
    ("D4", "VAR_NORMAL"),
    ("D4", "ES_NORMAL"),
    ("D4", "BT_INCUMPL_HIST"),
    ("D4", "KUPIEC_PVALOR"),
    ("D4", "CHRIST_PVALOR_CC"),
    ("D4", "BETA_MERCADO"),
    ("D5", "R_T"),
    ("D5", "Q_DIVIDENDOS"),
    ("D5", "SIGMA_HIST"),
    ("D5", "BS_PUT"),
    ("D5", "PUT_DELTA"),
    ("D5", "COLLAR_K_CALL"),
    ("D5", "VALOR_BONOS"),
    ("D5", "DURACION_MOD"),
    ("D5", "CONVEXIDAD"),
    ("D5", "CAMBIO_SHOCK_REAL"),
    ("D6", "T_CLASICO"),
    ("D6", "T_NW"),
    ("D6", "ALFA_ANUAL"),
    ("D6", "T_ALFA_NW"),
    ("D6", "GARCH_ALFA"),
    ("D6", "GARCH_BETA"),
    ("D6", "QLIKE_HIST"),
    ("D6", "QLIKE_EWMA"),
    ("D6", "QLIKE_GARCH"),
    ("D6", "MEJOR_MODELO"),
)
INPUT_FILES = (
    "maestro_emisores.csv",
    "precios_SCL.csv",
    "precios_NYC.csv",
    "tipo_cambio.csv",
    "eventos_corporativos.csv",
    "salidas_de_bolsa.csv",
    "parametros_riesgo.csv",
    "tasas_mercado.csv",
    "bonos_fondo.csv",
    "parametros_D5.csv",
    "tbill_3m.csv",
    "parametros_D6.csv",
)


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(2)


def load_calculator(name: str, source: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, source)
    if spec is None or spec.loader is None:
        fail(f"No se pudo cargar el módulo de cálculo {source.name}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_portfolio(data_dir: Path, rut: str) -> pd.DataFrame:
    path = data_dir / "carteras_E3.csv"
    if not path.is_file():
        fail(f"No se encontró {path}.")
    portfolios = pd.read_csv(path, dtype={"rut": "string", "id": "string"})
    required = {"rut", "id", "peso"}
    if not required.issubset(portfolios.columns):
        fail("carteras_E3.csv debe contener las columnas rut,id,peso.")

    selected = portfolios.loc[portfolios["rut"].str.strip() == rut.strip(), ["id", "peso"]].copy()
    if len(selected) != 20:
        fail(f"El RUT {rut} debe tener exactamente 20 emisores en carteras_E3.csv.")
    if selected["id"].isna().any() or selected["id"].duplicated().any():
        fail(f"La cartera del RUT {rut} contiene IDs vacíos o duplicados.")

    weights = pd.to_numeric(selected["peso"], errors="coerce")
    if (
        not weights.notna().all()
        or not weights.map(math.isfinite).all()
        or (weights < 0).any()
        or not math.isclose(float(weights.sum()), 1.0, rel_tol=0.0, abs_tol=1e-8)
    ):
        fail(f"La cartera del RUT {rut} tiene pesos inválidos o que no suman 1.")
    selected["peso"] = weights
    return selected


def collect_metrics(work_dir: Path) -> list[tuple[str, str]]:
    values_by_challenge: dict[str, dict[str, float]] = {}
    for challenge, (_, filename) in MODULE_FILES.items():
        path = work_dir / filename
        if not path.is_file():
            fail(f"El cálculo {challenge} no generó {filename}.")
        results = pd.read_csv(path)
        if not {"metrica", "valor"}.issubset(results.columns):
            fail(f"{filename} no contiene las columnas metrica,valor.")
        if results["metrica"].duplicated().any():
            fail(f"{filename} contiene métricas duplicadas.")
        values: dict[str, float] = {}
        for row in results.itertuples(index=False):
            value = pd.to_numeric(pd.Series([row.valor]), errors="coerce").iloc[0]
            if pd.isna(value) or not math.isfinite(float(value)):
                fail(f"{filename} contiene un valor inválido para {row.metrica}.")
            values[str(row.metrica)] = float(value)
        values_by_challenge[challenge] = values

    ordered: list[tuple[str, str]] = []
    for challenge, metric in METRIC_ORDER:
        if metric not in values_by_challenge[challenge]:
            fail(f"No se calculó la métrica {metric} ({challenge}).")
        ordered.append((metric, format(values_by_challenge[challenge][metric], ".15g")))
    return ordered


def run(data_dir: Path, rut: str, output_dir: Path) -> Path:
    data_dir = data_dir.expanduser()
    if not data_dir.is_dir():
        fail(f"La carpeta de datos no existe: {data_dir}.")
    data_dir = data_dir.resolve(strict=True)
    output_dir = output_dir.expanduser().resolve()
    try:
        common = os.path.commonpath((str(data_dir), str(output_dir)))
    except ValueError:
        common = ""
    if os.path.normcase(common) == os.path.normcase(str(data_dir)):
        fail("La carpeta de salida debe estar fuera de la carpeta de datos.")

    missing = [name for name in (*INPUT_FILES, "carteras_E3.csv")
               if not (data_dir / name).is_file()]
    if missing:
        fail(f"Faltan archivos de entrada: {', '.join(missing)}.")

    portfolio = read_portfolio(data_dir, rut)
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="herramienta_e3_") as temporary:
        work_dir = Path(temporary)
        for filename in INPUT_FILES:
            shutil.copyfile(data_dir / filename, work_dir / filename)
        portfolio.to_csv(work_dir / "cartera.csv", index=False, float_format="%.17g")

        for challenge, (module_file, _) in MODULE_FILES.items():
            module = load_calculator(
                f"e3_{challenge.lower()}_calculator", Path(__file__).resolve().parent / module_file
            )
            module.BASE_DIR = work_dir
            module.main()

        rows = collect_metrics(work_dir)
        generated_files = (
            "riesgo.csv",
            "calidad_datos.csv",
            "backtest.csv",
            "resultados_D5.csv",
            "calidad_tasas.csv",
            "resultados_D6.csv",
            "calidad_D6.csv",
        )
        for filename in generated_files:
            shutil.copyfile(work_dir / filename, output_dir / filename)
        diagnostics = (
            ("riesgo.csv", "diagnostico_D4.csv"),
            ("backtest.csv", "backtest_D4.csv"),
            ("resultados_D5.csv", "diagnostico_D5.csv"),
            ("resultados_D6.csv", "diagnostico_D6.csv"),
        )
        for source, destination in diagnostics:
            shutil.copyfile(work_dir / source, output_dir / destination)

    result_path = output_dir / "resultados_E3.csv"
    temporary_result = output_dir / "resultados_E3.csv.tmp"
    with temporary_result.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("metrica", "valor"))
        writer.writerows(rows)
    temporary_result.replace(result_path)
    return result_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calcula las 30 métricas E3 para el RUT indicado."
    )
    parser.add_argument("carpeta_datos", type=Path)
    parser.add_argument("RUT")
    parser.add_argument("carpeta_salida", type=Path)
    args = parser.parse_args()

    started = time.perf_counter()
    result_path = run(args.carpeta_datos, args.RUT, args.carpeta_salida)
    elapsed = time.perf_counter() - started
    print(f"Resultados guardados en: {result_path}")
    print(f"Tiempo total: {elapsed:.1f} segundos")


if __name__ == "__main__":
    main()
