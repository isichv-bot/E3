from __future__ import annotations

import calendar
import csv
import math
import unicodedata
from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
TRADING_DAYS = 252
CHUNK_SIZE = 500_000
NORMAL = NormalDist()


def fail(message: str) -> None:
    raise SystemExit(message)


def normalized(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value).strip().lower())
    return "".join(char for char in text if not unicodedata.combining(char))


def iso_day(value: str) -> int:
    try:
        return int(np.datetime64(value, "D").astype(np.int64))
    except (TypeError, ValueError):
        fail(f"Fecha inválida: {value!r}.")


def parse_days(values: pd.Series, date_format: str, label: str) -> np.ndarray:
    parsed = pd.to_datetime(values, format=date_format, errors="coerce")
    if parsed.isna().any():
        fail(f"{label} contiene fechas inválidas.")
    return parsed.to_numpy(dtype="datetime64[D]").astype(np.int32)


def allocate_tickers(values, ticker_codes: dict[str, int], code_tickers: list[str]) -> None:
    for ticker in pd.unique(values):
        if pd.isna(ticker):
            fail("Se encontró un ticker vacío.")
        name = str(ticker)
        if name not in ticker_codes:
            ticker_codes[name] = len(code_tickers)
            code_tickers.append(name)


def read_master(path: Path, ticker_codes: dict[str, int], code_tickers: list[str]):
    master = pd.read_csv(path, dtype="string")
    required = {"id", "ticker", "bolsa", "moneda", "desde", "hasta"}
    if not required.issubset(master.columns) or master.empty:
        fail("maestro_emisores.csv no contiene las columnas esperadas o está vacío.")
    if master[list(required)].isna().any().any():
        fail("maestro_emisores.csv contiene campos vacíos.")

    issuer_ids = sorted(master["id"].astype(str).unique())
    id_codes = {issuer_id: index for index, issuer_id in enumerate(issuer_ids)}
    master["id_code"] = master["id"].astype(str).map(id_codes).astype(np.int32)
    master["start_day"] = np.asarray(
        [iso_day(value) for value in master["desde"].astype(str)], dtype=np.int32
    )
    master["end_day"] = np.asarray(
        [iso_day(value) for value in master["hasta"].astype(str)], dtype=np.int32
    )
    if (master["start_day"] > master["end_day"]).any():
        fail("maestro_emisores.csv contiene vigencias con fechas invertidas.")

    allocate_tickers(master["ticker"], ticker_codes, code_tickers)
    intervals: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for row in master.itertuples(index=False):
        intervals[str(row.ticker)].append(
            (int(row.start_day), int(row.end_day), int(row.id_code))
        )
    for ticker, spans in intervals.items():
        spans.sort()
        for previous, current in zip(spans, spans[1:]):
            if current[0] <= previous[1]:
                fail(f"Vigencias superpuestas para el ticker {ticker}.")
    return issuer_ids, id_codes, intervals


def resolve_ids(
    prices: pd.DataFrame,
    intervals: dict[str, list[tuple[int, int, int]]],
    code_tickers: list[str],
) -> np.ndarray:
    ticker_codes = prices["ticker_code"].to_numpy(dtype=np.int32)
    days = prices["day"].to_numpy(dtype=np.int32)
    order = np.argsort(ticker_codes, kind="stable")
    sorted_codes = ticker_codes[order]
    boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_codes)) + 1, len(order)]
    issuer_codes = np.full(len(prices), -1, dtype=np.int32)

    for left, right in zip(boundaries[:-1], boundaries[1:]):
        ticker_code = int(sorted_codes[left])
        spans = intervals.get(code_tickers[ticker_code])
        if not spans:
            continue
        row_indices = order[left:right]
        row_days = days[row_indices]
        starts = np.fromiter((span[0] for span in spans), dtype=np.int32)
        ends = np.fromiter((span[1] for span in spans), dtype=np.int32)
        ids = np.fromiter((span[2] for span in spans), dtype=np.int32)
        selected = np.searchsorted(starts, row_days, side="right") - 1
        valid = selected >= 0
        valid_indices = np.flatnonzero(valid)
        if len(valid_indices):
            valid[valid_indices] &= row_days[valid_indices] <= ends[selected[valid_indices]]
        if valid.any():
            issuer_codes[row_indices[valid]] = ids[selected[valid]]
    return issuer_codes


def read_prices(
    path: Path,
    date_column: str,
    price_column: str,
    date_format: str,
    separator: str,
    decimal: str,
    cutoff_day: int,
    relevant_tickers: set[str],
    ticker_codes: dict[str, int],
    code_tickers: list[str],
) -> tuple[pd.DataFrame, np.ndarray]:
    chunks: list[pd.DataFrame] = []
    date_chunks: list[np.ndarray] = []
    columns = [date_column, "ticker", price_column, "version"]
    try:
        reader = pd.read_csv(
            path,
            sep=separator,
            decimal=decimal,
            usecols=columns,
            dtype={
                date_column: "string",
                "ticker": "string",
                price_column: np.float64,
                "version": np.int32,
            },
            chunksize=CHUNK_SIZE,
            low_memory=False,
        )
        for chunk in reader:
            if chunk[columns].isna().any().any():
                fail(f"{path.name} contiene fechas, tickers, precios o versiones vacíos.")
            prices = chunk[price_column].to_numpy(dtype=np.float64)
            versions = chunk["version"].to_numpy(dtype=np.int32)
            if not np.isfinite(prices).all() or (prices <= 0).any() or (versions < 0).any():
                fail(f"{path.name} contiene precios o versiones inválidos.")

            days = parse_days(chunk[date_column], date_format, path.name)
            before_cutoff = days <= cutoff_day
            if before_cutoff.any():
                date_chunks.append(np.unique(days[before_cutoff]))
            relevant = before_cutoff & chunk["ticker"].isin(relevant_tickers).to_numpy()
            if not relevant.any():
                continue
            selected = chunk.loc[relevant, ["ticker", price_column, "version"]]
            allocate_tickers(selected["ticker"], ticker_codes, code_tickers)
            chunks.append(
                pd.DataFrame(
                    {
                        "day": days[relevant],
                        "ticker_code": selected["ticker"].map(ticker_codes).to_numpy(
                            dtype=np.int32
                        ),
                        "price": selected[price_column].to_numpy(dtype=np.float64),
                        "version": selected["version"].to_numpy(dtype=np.int32),
                    }
                )
            )
    except FileNotFoundError:
        fail(f"No se encontró {path.name}.")
    except (ValueError, pd.errors.ParserError) as error:
        fail(f"No se pudo leer {path.name}: {error}")

    if not date_chunks:
        fail(f"{path.name} no contiene fechas hasta la fecha de valoración.")
    if not chunks:
        fail(f"{path.name} no contiene precios de la cartera hasta la fecha de valoración.")

    prices = pd.concat(chunks, ignore_index=True)
    maximum_versions = prices.groupby(["day", "ticker_code"])["version"].transform("max")
    maximum_rows = prices.loc[prices["version"] == maximum_versions]
    if maximum_rows.duplicated(["day", "ticker_code"]).any():
        fail(f"{path.name} tiene empates en la versión máxima para ticker/fecha.")
    prices.sort_values(
        ["day", "ticker_code", "version"], kind="mergesort", inplace=True
    )
    prices.drop_duplicates(["day", "ticker_code"], keep="last", inplace=True)
    calendar_days = np.unique(np.concatenate(date_chunks)).astype(np.int32)
    return (
        prices[["day", "ticker_code", "price"]].reset_index(drop=True),
        calendar_days,
    )


def read_fx(path: Path, cutoff_day: int) -> tuple[np.ndarray, np.ndarray]:
    fx = pd.read_csv(
        path, sep=";", decimal=",", dtype={"fecha": "string", "clp_por_usd": np.float64}
    )
    if not {"fecha", "clp_por_usd"}.issubset(fx.columns) or fx.empty:
        fail("tipo_cambio.csv no contiene las columnas esperadas o está vacío.")
    days = parse_days(fx["fecha"], "%d-%m-%Y", path.name)
    values = fx["clp_por_usd"].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values <= 0).any():
        fail("tipo_cambio.csv contiene valores inválidos.")
    keep = days <= cutoff_day
    days, values = days[keep], values[keep]
    order = np.argsort(days, kind="stable")
    days, values = days[order], values[order]
    if len(days) == 0 or len(np.unique(days)) != len(days):
        fail("tipo_cambio.csv no tiene fechas válidas y únicas hasta la valoración.")
    return days, values


def read_events(
    path: Path,
    ticker_codes: dict[str, int],
    code_tickers: list[str],
    intervals: dict[str, list[tuple[int, int, int]]],
) -> pd.DataFrame:
    events = pd.read_csv(path, dtype={"ticker": "string", "fecha": "string", "tipo": "string"})
    required = {"ticker", "fecha", "tipo", "valor"}
    if not required.issubset(events.columns) or events.empty:
        fail("eventos_corporativos.csv no contiene las columnas esperadas o está vacío.")
    if events[list(required)].isna().any().any():
        fail("eventos_corporativos.csv contiene campos vacíos.")
    values = pd.to_numeric(events["valor"], errors="coerce").to_numpy(dtype=np.float64)
    event_types = events["tipo"].str.upper()
    if not np.isfinite(values).all() or not event_types.isin(["SPLIT", "DIVIDENDO"]).all():
        fail("eventos_corporativos.csv contiene valores o tipos de evento inválidos.")
    if ((event_types == "SPLIT") & (values <= 0)).any():
        fail("eventos_corporativos.csv contiene factores de split no positivos.")
    if ((event_types == "DIVIDENDO") & (values < 0)).any():
        fail("eventos_corporativos.csv contiene dividendos negativos.")

    days = parse_days(events["fecha"], "%Y-%m-%d", path.name)
    allocate_tickers(events["ticker"], ticker_codes, code_tickers)
    mapped = pd.DataFrame(
        {
            "day": days,
            "ticker_code": events["ticker"].map(ticker_codes).to_numpy(dtype=np.int32),
            "event_type": event_types.to_numpy(),
            "value": values,
        }
    )
    mapped["id_code"] = resolve_ids(mapped, intervals, code_tickers)
    if (mapped["id_code"] < 0).any():
        fail("Hay eventos cuyo ticker no estaba vigente en maestro_emisores.csv.")
    mapped["split"] = np.where(mapped["event_type"] == "SPLIT", mapped["value"], 1.0)
    mapped["dividend"] = np.where(
        mapped["event_type"] == "DIVIDENDO", mapped["value"], 0.0
    )
    return mapped.groupby(["id_code", "day"], as_index=False).agg(
        split=("split", "prod"), dividend=("dividend", "sum")
    )


def read_exits(path: Path, id_codes: dict[str, int]):
    exits = pd.read_csv(
        path,
        sep=";",
        decimal=",",
        dtype={"id": "string", "ultimo_dia": "string", "evento": "string"},
    )
    required = {"id", "ultimo_dia", "evento", "retorno_final"}
    if not required.issubset(exits.columns) or exits["id"].duplicated().any():
        fail("salidas_de_bolsa.csv no contiene las columnas esperadas o tiene IDs duplicados.")
    if exits["id"].isna().any() or (~exits["id"].astype(str).isin(id_codes)).any():
        fail("salidas_de_bolsa.csv contiene emisores ausentes del maestro.")
    returns = pd.to_numeric(exits["retorno_final"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(returns).all() or (returns < -1).any():
        fail("salidas_de_bolsa.csv contiene retornos finales inválidos.")
    days = np.asarray(
        [iso_day(value) for value in exits["ultimo_dia"].astype(str)], dtype=np.int32
    )
    ids = exits["id"].astype(str).map(id_codes).to_numpy(dtype=np.int32)
    return dict(zip(ids.tolist(), days.tolist())), dict(zip(ids.tolist(), returns.tolist()))


def portfolio_returns(
    cutoff_day: int,
    start_day: int,
    portfolio: pd.DataFrame,
    id_codes: dict[str, int],
    intervals: dict[str, list[tuple[int, int, int]]],
    issuer_ids: list[str],
    ticker_codes: dict[str, int],
    code_tickers: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    ids = portfolio["id"].astype(str).map(id_codes).to_numpy(dtype=np.int32)
    weights = pd.to_numeric(portfolio["peso"], errors="coerce").to_numpy(dtype=np.float64)
    if (
        len(portfolio) != 20
        or portfolio["id"].isna().any()
        or portfolio["id"].duplicated().any()
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or not np.isclose(weights.sum(), 1.0, atol=1e-8)
    ):
        fail("cartera.csv debe tener 20 IDs únicos y pesos válidos que sumen 1.")
    if (~portfolio["id"].astype(str).isin(id_codes)).any():
        fail("cartera.csv contiene emisores ausentes del maestro.")
    weight_by_id = dict(zip(ids.tolist(), weights.tolist()))
    portfolio_ids = set(ids.tolist())
    relevant_tickers = {
        ticker
        for ticker, spans in intervals.items()
        if any(issuer in portfolio_ids for _, _, issuer in spans)
    }

    exits_path = BASE_DIR / "salidas_de_bolsa.csv"
    exit_days, exit_returns = read_exits(exits_path, id_codes)
    exit_day_by_id = np.full(len(issuer_ids), np.iinfo(np.int32).max, dtype=np.int32)
    for issuer, day in exit_days.items():
        exit_day_by_id[issuer] = day

    market_frames: list[pd.DataFrame] = []
    market_calendars: list[np.ndarray] = []
    configs = (
        ("precios_SCL.csv", "fecha", "cierre", "%d/%m/%Y", ";", ",", "SCL"),
        ("precios_NYC.csv", "date", "close", "%Y-%m-%d", ",", ".", "NYC"),
    )
    for filename, date_col, price_col, date_fmt, sep, decimal, exchange in configs:
        raw_prices, market_days = read_prices(
            BASE_DIR / filename,
            date_col,
            price_col,
            date_fmt,
            sep,
            decimal,
            cutoff_day,
            relevant_tickers,
            ticker_codes,
            code_tickers,
        )
        market_calendars.append(market_days)
        issuer_codes = resolve_ids(raw_prices, intervals, code_tickers)
        days = raw_prices["day"].to_numpy(dtype=np.int32)
        keep = np.isin(issuer_codes, list(portfolio_ids))
        keep &= days <= exit_day_by_id[np.maximum(issuer_codes, 0)]
        accepted = raw_prices.loc[keep, ["day", "price", "ticker_code"]].copy()
        accepted["id_code"] = issuer_codes[keep]
        if exchange == "SCL":
            fx_days, fx_values = read_fx(BASE_DIR / "tipo_cambio.csv", cutoff_day)
            fx_indices = np.searchsorted(
                fx_days, accepted["day"].to_numpy(dtype=np.int32), side="right"
            ) - 1
            if (fx_indices < 0).any():
                fail("Falta un tipo de cambio previo para precios de Santiago.")
            accepted["fx"] = fx_values[fx_indices]
        else:
            accepted["fx"] = 1.0
        market_frames.append(accepted)

    calendar_days = np.unique(np.concatenate(market_calendars)).astype(np.int32)
    calendar_days = calendar_days[calendar_days <= cutoff_day]
    if len(calendar_days) == 0 or cutoff_day not in calendar_days:
        fail("No hay observación de mercado en la fecha de valoración.")
    prices = pd.concat(market_frames, ignore_index=True)
    if prices.duplicated(["id_code", "day"]).any():
        fail("Hay más de un precio diario por emisor tras mapear los tickers.")

    events = read_events(
        BASE_DIR / "eventos_corporativos.csv", ticker_codes, code_tickers, intervals
    )
    events = events.loc[events["day"] <= cutoff_day]
    prices = prices.merge(
        events, on=["id_code", "day"], how="left", validate="one_to_one"
    )
    prices["split"] = prices["split"].fillna(1.0)
    prices["dividend"] = prices["dividend"].fillna(0.0)
    prices.sort_values(["id_code", "day"], kind="mergesort", inplace=True)
    prices["usd_close"] = prices["price"] / prices["fx"]
    prices["usd_split_close"] = prices["price"] * prices["split"] / prices["fx"]
    prices["previous_usd_close"] = prices.groupby("id_code", sort=False)[
        "usd_close"
    ].shift()
    has_previous = prices["previous_usd_close"].notna()
    prices["return"] = 0.0
    prices["dividend_yield"] = 0.0
    prices.loc[has_previous, "return"] = (
        prices.loc[has_previous, "usd_split_close"]
        / prices.loc[has_previous, "previous_usd_close"]
        - 1.0
    )
    prices.loc[has_previous, "dividend_yield"] = (
        prices.loc[has_previous, "dividend"]
        / prices.loc[has_previous, "fx"]
        / (
            prices.loc[has_previous, "previous_usd_close"]
            * prices.loc[has_previous, "split"]
        )
    )
    if not np.isfinite(prices["return"]).all() or (prices["return"] < -1).any():
        fail("Los retornos de precio calculados contienen valores inválidos.")
    if int(prices["day"].min()) > start_day:
        fail("Faltan precios anteriores para iniciar la serie de retornos.")

    returns = np.zeros(len(calendar_days), dtype=np.float64)
    dividends = np.zeros(len(calendar_days), dtype=np.float64)
    for issuer, weight in weight_by_id.items():
        issuer_rows = prices.loc[prices["id_code"] == issuer]
        indices = np.searchsorted(
            calendar_days, issuer_rows["day"].to_numpy(dtype=np.int32), side="left"
        )
        np.add.at(
            returns, indices, weight * issuer_rows["return"].to_numpy(dtype=np.float64)
        )
        np.add.at(
            dividends,
            indices,
            weight * issuer_rows["dividend_yield"].to_numpy(dtype=np.float64),
        )

    for issuer, final_return in exit_returns.items():
        if issuer not in weight_by_id:
            continue
        payout_index = int(np.searchsorted(calendar_days, exit_days[issuer], side="right"))
        if payout_index < len(calendar_days):
            returns[payout_index] += weight_by_id[issuer] * final_return

    first = int(np.searchsorted(calendar_days, start_day, side="left"))
    last = int(np.searchsorted(calendar_days, cutoff_day, side="right"))
    if last == 0 or calendar_days[last - 1] != cutoff_day:
        fail("La serie de retornos no termina en la fecha de valoración.")
    sample_returns = returns[first:last]
    sample_dividends = dividends[first:last]
    if len(sample_returns) <= 1:
        fail("No hay suficientes retornos entre inicio y fecha de valoración.")
    return sample_returns, sample_dividends


def read_parameters(path: Path) -> dict[str, object]:
    params = pd.read_csv(path)
    required = {
        "fecha_valoracion",
        "inicio",
        "ventana",
        "lambda",
        "garch_alfa",
        "garch_beta",
        "S0",
        "k_put",
        "T",
        "horizonte_dias",
        "N_binomial",
        "n_mc",
        "semilla_mc",
        "shock_pb",
    }
    if len(params) != 1 or not required.issubset(params.columns):
        fail("parametros_D5.csv debe tener una fila y todas las columnas esperadas.")
    row = params.iloc[0]
    try:
        result: dict[str, object] = {
            "valuation_day": iso_day(str(row["fecha_valoracion"])),
            "start_day": iso_day(str(row["inicio"])),
            "window": int(row["ventana"]),
            "decay": float(row["lambda"]),
            "alpha": float(row["garch_alfa"]),
            "beta": float(row["garch_beta"]),
            "s0": float(row["S0"]),
            "k_put": float(row["k_put"]),
            "maturity": float(row["T"]),
            "horizon": int(row["horizonte_dias"]),
            "n_binomial": int(row["N_binomial"]),
            "n_mc": int(row["n_mc"]),
            "seed": int(row["semilla_mc"]),
            "shock": float(row["shock_pb"]) / 10_000.0,
        }
    except (TypeError, ValueError, OverflowError):
        fail("parametros_D5.csv contiene parámetros no numéricos.")
    if (
        result["window"] < 2
        or not 0 <= result["decay"] <= 1
        or result["alpha"] < 0
        or result["beta"] < 0
        or result["alpha"] + result["beta"] >= 1
        or result["s0"] <= 0
        or not 0 < result["k_put"] < 1
        or result["maturity"] <= 0
        or result["horizon"] < 1
        or result["n_binomial"] < 1
        or result["n_mc"] < 2
        or result["n_mc"] % 2 != 0
        or result["shock"] <= 0
    ):
        fail("parametros_D5.csv contiene parámetros fuera de rango.")
    return result


def normalize_rate(value: float) -> tuple[float, bool]:
    is_percent = abs(value) > 0.25
    return (value / 100.0 if is_percent else value), is_percent


def read_rates(path: Path):
    rates = pd.read_csv(path, comment="#")
    required = {"instrumento", "plazo", "unidad", "tasa", "convencion", "estado", "version"}
    if not required.issubset(rates.columns) or rates.empty:
        fail("tasas_mercado.csv no contiene las columnas esperadas o está vacío.")
    for column in ("instrumento", "unidad", "convencion", "estado"):
        if rates[column].isna().any():
            fail(f"tasas_mercado.csv contiene valores vacíos en {column}.")
    for column in ("plazo", "tasa", "version"):
        rates[column] = pd.to_numeric(rates[column], errors="coerce")
    if (
        rates[["plazo", "tasa", "version"]].isna().any().any()
        or not np.isfinite(rates[["plazo", "tasa", "version"]].to_numpy(dtype=float)).all()
        or (rates["plazo"] <= 0).any()
        or (rates["version"] < 0).any()
        or not np.equal(rates["version"], np.floor(rates["version"])).all()
    ):
        fail("tasas_mercado.csv contiene plazos, tasas o versiones inválidos.")

    data_rows = len(rates)
    max_versions = rates.groupby("instrumento")["version"].transform("max")
    old_count = int((rates["version"] < max_versions).sum())
    latest = rates.loc[rates["version"] == max_versions].copy()
    latest["estado_norm"] = latest["estado"].map(normalized)
    stale_count = int((latest["estado_norm"] != "ok").sum())
    used = latest.loc[latest["estado_norm"] == "ok"].copy()
    if used.empty:
        fail("No hay cotizaciones de tasas vigentes con estado ok.")

    maturities: list[float] = []
    continuous: list[float] = []
    percent_flags: list[bool] = []
    conventions: list[str] = []
    units: list[str] = []
    for row in used.itertuples(index=False):
        unit = normalized(row.unidad)
        if unit in {"ano", "anos", "year", "years", "yr", "yrs"}:
            maturity = float(row.plazo)
        elif unit in {"mes", "meses", "month", "months", "mo"}:
            maturity = float(row.plazo) / 12.0
        elif unit in {"dia", "dias", "day", "days", "d"}:
            maturity = float(row.plazo) / 365.0
        else:
            fail(f"Unidad de plazo desconocida en tasas_mercado.csv: {row.unidad!r}.")
        quote, is_percent = normalize_rate(float(row.tasa))
        convention = normalized(row.convencion)
        if convention in {"continua", "continuo", "continuous", "cc"}:
            zero = quote
            convention_group = "continuous"
        elif convention in {"efectiva_anual", "efectiva", "effective_annual"}:
            if quote <= -1.0:
                fail("Una tasa efectiva anual debe ser mayor que -100%.")
            zero = math.log1p(quote)
            convention_group = "effective"
        elif convention in {
            "nominal_semestral",
            "nominal_semianual",
            "nominal_semiannual",
        }:
            if quote <= -2.0:
                fail("Una tasa nominal semestral debe ser mayor que -200%.")
            zero = 2.0 * math.log1p(quote / 2.0)
            convention_group = "nominal"
        else:
            fail(f"Convención desconocida en tasas_mercado.csv: {row.convencion!r}.")
        maturities.append(maturity)
        continuous.append(zero)
        percent_flags.append(is_percent)
        conventions.append(convention_group)
        units.append(unit)

    quality = [
        ("FILAS_TASAS", data_rows),
        ("FILAS_VERSION_ANTIGUA", old_count),
        ("FILAS_STALE", stale_count),
        ("TASAS_USADAS", len(used)),
        ("TASAS_EN_PORCENTAJE", int(sum(percent_flags))),
        ("PLAZOS_EN_DIAS", sum(unit in {"dia", "dias", "day", "days", "d"} for unit in units)),
        ("PLAZOS_EN_MESES", sum(unit in {"mes", "meses", "month", "months", "mo"} for unit in units)),
        ("TASAS_CONTINUAS", conventions.count("continuous")),
        ("TASAS_EFECTIVAS", conventions.count("effective")),
        ("TASAS_NOMINAL_SEMESTRAL", conventions.count("nominal")),
    ]
    return (
        np.asarray(maturities, dtype=np.float64),
        np.asarray(continuous, dtype=np.float64),
        quality,
    )


def fit_nss(maturities: np.ndarray, zero_rates: np.ndarray):
    if len(maturities) < 4:
        fail("Se necesitan al menos cuatro cotizaciones válidas para ajustar NSS.")

    def factor(t: float, tau: float) -> np.ndarray:
        x = maturities / tau
        return -np.expm1(-x) / x

    best_error = math.inf
    best = None
    for tau1_index in range(1, 21):
        tau1 = tau1_index * 0.25
        f1 = factor(tau1, tau1)
        e1 = np.exp(-maturities / tau1)
        for tau2_index in range(11, 41):
            tau2 = tau2_index * 0.5
            f2 = factor(tau2, tau2)
            e2 = np.exp(-maturities / tau2)
            design = np.column_stack((np.ones(len(maturities)), f1, f1 - e1, f2 - e2))
            beta, _, _, _ = np.linalg.lstsq(design, zero_rates, rcond=None)
            residual = zero_rates - design @ beta
            error = float(residual @ residual)
            if error < best_error:
                best_error = error
                best = (beta, tau1, tau2)
    if best is None:
        fail("No fue posible ajustar la curva NSS.")
    beta, tau1, tau2 = best
    rmse_bp = math.sqrt(best_error / len(maturities)) * 10_000.0
    return beta, tau1, tau2, rmse_bp


def nss_rate(maturity: float, beta: np.ndarray, tau1: float, tau2: float) -> float:
    if maturity <= 0:
        return float(beta[0] + beta[1] + beta[2])

    def factor(tau: float) -> float:
        x = maturity / tau
        return -math.expm1(-x) / x

    f1 = factor(tau1)
    f2 = factor(tau2)
    return float(
        beta[0]
        + beta[1] * f1
        + beta[2] * (f1 - math.exp(-maturity / tau1))
        + beta[3] * (f2 - math.exp(-maturity / tau2))
    )


def black_scholes(
    spot: float, strike: float, rate: float, dividend: float, sigma: float, maturity: float
) -> tuple[float, float, float, float, float]:
    if sigma <= 0 or maturity <= 0:
        fail("La volatilidad y el plazo de las opciones deben ser positivos.")
    root_t = math.sqrt(maturity)
    d1 = (
        math.log(spot / strike)
        + (rate - dividend + 0.5 * sigma * sigma) * maturity
    ) / (sigma * root_t)
    d2 = d1 - sigma * root_t
    discount_q = math.exp(-dividend * maturity)
    discount_r = math.exp(-rate * maturity)
    call = spot * discount_q * NORMAL.cdf(d1) - strike * discount_r * NORMAL.cdf(d2)
    put = strike * discount_r * NORMAL.cdf(-d2) - spot * discount_q * NORMAL.cdf(-d1)
    density = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    put_delta = discount_q * (NORMAL.cdf(d1) - 1.0)
    gamma = discount_q * density / (spot * sigma * root_t)
    vega_one_unit = spot * discount_q * density * root_t
    return put, call, put_delta, gamma, vega_one_unit * 0.01


def binomial_put(
    spot: float, strike: float, rate: float, dividend: float, sigma: float, maturity: float, steps: int
) -> float:
    dt = maturity / steps
    up = math.exp(sigma * math.sqrt(dt))
    down = 1.0 / up
    probability = (math.exp((rate - dividend) * dt) - down) / (up - down)
    if not 0 <= probability <= 1:
        fail("La probabilidad neutral al riesgo del árbol binomial queda fuera de [0,1].")
    indices = np.arange(steps + 1, dtype=np.float64)
    values = np.maximum(
        strike - spot * np.power(up, indices) * np.power(down, steps - indices), 0.0
    )
    discount = math.exp(-rate * dt)
    for level in range(steps - 1, -1, -1):
        values = discount * (
            probability * values[1 : level + 2]
            + (1.0 - probability) * values[: level + 1]
        )
    return float(values[0])


def monte_carlo_put(
    spot: float,
    strike: float,
    rate: float,
    dividend: float,
    sigma: float,
    maturity: float,
    simulations: int,
    seed: int,
) -> tuple[float, float]:
    pairs = simulations // 2
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(pairs)
    drift = (rate - dividend - 0.5 * sigma * sigma) * maturity
    diffusion = sigma * math.sqrt(maturity) * z
    plus = np.maximum(strike - spot * np.exp(drift + diffusion), 0.0)
    minus = np.maximum(strike - spot * np.exp(drift - diffusion), 0.0)
    pair_payoffs = 0.5 * (plus + minus)
    discount = math.exp(-rate * maturity)
    return (
        float(discount * np.mean(pair_payoffs)),
        float(discount * np.std(pair_payoffs, ddof=1) / math.sqrt(pairs)),
    )


def add_months(value: date, months: int) -> date:
    month_index = value.year * 12 + value.month - 1 + months
    year, month_zero = divmod(month_index, 12)
    month = month_zero + 1
    day = min(value.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def read_bonds(path: Path, valuation_day: int):
    bonds = pd.read_csv(path, dtype={"bono": "string", "vencimiento": "string"})
    required = {"bono", "nominal_usd_mm", "cupon_anual_pct", "frecuencia", "vencimiento"}
    if not required.issubset(bonds.columns) or bonds.empty:
        fail("bonos_fondo.csv no contiene las columnas esperadas o está vacío.")
    for column in ("nominal_usd_mm", "cupon_anual_pct", "frecuencia"):
        bonds[column] = pd.to_numeric(bonds[column], errors="coerce")
    if (
        bonds[["nominal_usd_mm", "cupon_anual_pct", "frecuencia"]].isna().any().any()
        or not np.isfinite(
            bonds[["nominal_usd_mm", "cupon_anual_pct", "frecuencia"]]
            .to_numpy(dtype=np.float64)
        ).all()
        or (bonds["nominal_usd_mm"] <= 0).any()
        or (bonds["cupon_anual_pct"] < 0).any()
        or (bonds["frecuencia"] <= 0).any()
        or not np.equal(bonds["frecuencia"], np.floor(bonds["frecuencia"])).all()
        or bonds["bono"].isna().any()
        or bonds["bono"].duplicated().any()
    ):
        fail("bonos_fondo.csv contiene valores inválidos.")
    bonds["maturity_day"] = np.asarray(
        [iso_day(value) for value in bonds["vencimiento"].astype(str)], dtype=np.int32
    )
    active = bonds.loc[bonds["maturity_day"] > valuation_day].copy()
    expired_count = int((bonds["maturity_day"] <= valuation_day).sum())
    return active, expired_count


def value_bonds(
    bonds: pd.DataFrame,
    valuation_day: int,
    beta: np.ndarray,
    tau1: float,
    tau2: float,
    shock: float,
) -> tuple[float, float, float, float, float, float, float]:
    if bonds.empty:
        fail("No hay bonos vigentes para calcular valor, duración y convexidad.")
    valuation_date = date.fromordinal(date(1970, 1, 1).toordinal() + valuation_day)
    cashflows: list[tuple[float, float]] = []
    for row in bonds.itertuples(index=False):
        maturity_date = date.fromisoformat(str(row.vencimiento))
        frequency = int(row.frecuencia)
        if 12 % frequency != 0:
            fail(f"La frecuencia de cupones del bono {row.bono} no divide 12 meses.")
        interval = 12 // frequency
        coupon = float(row.nominal_usd_mm) * float(row.cupon_anual_pct) / 100.0 / frequency
        periods = 0
        while True:
            payment_date = add_months(maturity_date, -periods * interval)
            if payment_date <= valuation_date:
                break
            amount = coupon
            if payment_date == maturity_date:
                amount += float(row.nominal_usd_mm)
            t = (payment_date - valuation_date).days / 365.0
            cashflows.append((t, amount))
            periods += 1

    if not cashflows:
        fail("No se generaron flujos de caja futuros para los bonos vigentes.")
    times = np.asarray([item[0] for item in cashflows], dtype=np.float64)
    amounts = np.asarray([item[1] for item in cashflows], dtype=np.float64)
    rates = np.asarray([nss_rate(float(t), beta, tau1, tau2) for t in times])

    def value(shift: float = 0.0) -> float:
        return float(np.sum(amounts * np.exp(-(rates + shift) * times)))

    base = value()
    down = value(-0.0001)
    up = value(0.0001)
    duration = (down - up) / (2.0 * base * 0.0001)
    convexity = (up + down - 2.0 * base) / (base * 0.0001**2)
    dv01 = (down - up) / 2.0
    shocked = value(shock)
    real_change = shocked / base - 1.0
    duration_change = -duration * shock
    duration_convexity_change = duration_change + 0.5 * convexity * shock * shock
    return (
        base,
        duration,
        convexity,
        dv01,
        real_change,
        duration_change,
        duration_convexity_change,
    )


def write_csv(path: Path, header: tuple[str, str], rows: list[tuple[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for name, value in rows:
            if isinstance(value, (int, np.integer)):
                text = str(int(value))
            else:
                number = float(value)
                if not math.isfinite(number):
                    fail(f"El resultado {name} no es finito.")
                text = format(number, ".15g")
            writer.writerow((name, text))


def main() -> None:
    if not (BASE_DIR / "cartera.csv").is_file():
        fail(
            "calculos_d5.py es un módulo interno y necesita cartera.csv. "
            "Ejecute herramienta_E3.py con carpeta_datos, RUT y carpeta_salida."
        )
    params = read_parameters(BASE_DIR / "parametros_D5.csv")
    valuation_day = int(params["valuation_day"])
    start_day = int(params["start_day"])
    if start_day > valuation_day:
        fail("La fecha de inicio es posterior a la fecha de valoración.")

    portfolio = pd.read_csv(BASE_DIR / "cartera.csv", dtype={"id": "string"})
    ticker_codes: dict[str, int] = {}
    code_tickers: list[str] = []
    issuer_ids, id_codes, intervals = read_master(
        BASE_DIR / "maestro_emisores.csv", ticker_codes, code_tickers
    )
    returns, daily_dividends = portfolio_returns(
        valuation_day,
        start_day,
        portfolio,
        id_codes,
        intervals,
        issuer_ids,
        ticker_codes,
        code_tickers,
    )
    window = int(params["window"])
    horizon = int(params["horizon"])
    if len(returns) <= window:
        fail("La muestra no alcanza la ventana de volatilidad indicada.")

    sigma_hist = float(np.std(returns[-window:], ddof=1) * math.sqrt(TRADING_DAYS))

    initial_variance = float(np.var(returns[:window], ddof=1))
    if not math.isfinite(initial_variance) or initial_variance <= 0:
        fail("La varianza inicial para EWMA/GARCH debe ser positiva y finita.")
    decay = float(params["decay"])
    ewma_variance = initial_variance
    for ret in returns[window:-1]:
        ewma_variance = decay * ewma_variance + (1.0 - decay) * ret * ret
    ewma_next = decay * ewma_variance + (1.0 - decay) * returns[-1] ** 2
    sigma_ewma = math.sqrt(ewma_next * TRADING_DAYS)

    alpha = float(params["alpha"])
    beta_garch = float(params["beta"])
    long_run_variance = initial_variance
    omega = (1.0 - alpha - beta_garch) * long_run_variance
    conditional_variance = initial_variance
    for ret in returns[window:-1]:
        conditional_variance = omega + alpha * ret * ret + beta_garch * conditional_variance
    next_variance = omega + alpha * returns[-1] ** 2 + beta_garch * conditional_variance
    persistence = alpha + beta_garch
    horizon_variances = long_run_variance + (
        persistence ** np.arange(horizon, dtype=np.float64)
    ) * (next_variance - long_run_variance)
    if (horizon_variances <= 0).any() or not np.isfinite(horizon_variances).all():
        fail("El pronóstico GARCH produjo varianzas inválidas.")
    sigma_garch = float(math.sqrt(float(np.mean(horizon_variances)) * TRADING_DAYS))

    dividend_window = daily_dividends[-min(252, len(daily_dividends)) :]
    dividend_sum = float(np.sum(dividend_window))
    if dividend_sum <= -1.0:
        fail("La suma de rendimientos por dividendos no permite calcular q.")
    q_dividends = math.log1p(dividend_sum)

    maturities, zero_rates, rate_quality = read_rates(BASE_DIR / "tasas_mercado.csv")
    curve_beta, tau1, tau2, rmse_bp = fit_nss(maturities, zero_rates)
    maturity = float(params["maturity"])
    rate_t = nss_rate(maturity, curve_beta, tau1, tau2)

    spot = float(params["s0"])
    strike = float(params["k_put"]) * spot
    put, call, put_delta, put_gamma, put_vega = black_scholes(
        spot, strike, rate_t, q_dividends, sigma_garch, maturity
    )
    put_hist, _, _, _, _ = black_scholes(
        spot, strike, rate_t, q_dividends, sigma_hist, maturity
    )
    put_ewma, _, _, _, _ = black_scholes(
        spot, strike, rate_t, q_dividends, sigma_ewma, maturity
    )
    parity = call - put - (
        spot * math.exp(-q_dividends * maturity) - strike * math.exp(-rate_t * maturity)
    )
    bin_put = binomial_put(
        spot,
        strike,
        rate_t,
        q_dividends,
        sigma_garch,
        maturity,
        int(params["n_binomial"]),
    )
    mc_put, mc_se = monte_carlo_put(
        spot,
        strike,
        rate_t,
        q_dividends,
        sigma_garch,
        maturity,
        int(params["n_mc"]),
        int(params["seed"]),
    )
    d1 = (
        math.log(spot / strike)
        + (rate_t - q_dividends + 0.5 * sigma_garch**2) * maturity
    ) / (sigma_garch * math.sqrt(maturity))
    d2 = d1 - sigma_garch * math.sqrt(maturity)
    exercise_probability = NORMAL.cdf(-d2)
    max_covered_loss = (spot - strike + put * math.exp(rate_t * maturity)) / spot

    call_at_spot = black_scholes(
        spot, spot, rate_t, q_dividends, sigma_garch, maturity
    )[1]
    if call_at_spot + 1e-12 < put:
        fail("No existe un collar de costo cero con K_call > S0 para estos parámetros.")
    lower, upper = spot, 2.0 * spot
    for _ in range(100):
        if black_scholes(spot, upper, rate_t, q_dividends, sigma_garch, maturity)[1] <= put:
            break
        upper *= 2.0
    else:
        fail("No se pudo acotar el strike de la call del collar.")
    for _ in range(100):
        middle = 0.5 * (lower + upper)
        middle_call = black_scholes(
            spot, middle, rate_t, q_dividends, sigma_garch, maturity
        )[1]
        if middle_call > put:
            lower = middle
        else:
            upper = middle
    collar_strike = 0.5 * (lower + upper)

    bonds, expired_count = read_bonds(BASE_DIR / "bonos_fondo.csv", valuation_day)
    bond_results = value_bonds(
        bonds, valuation_day, curve_beta, tau1, tau2, float(params["shock"])
    )
    rate_quality.append(("BONOS_VENCIDOS", expired_count))

    metrics = [
        ("NSS_B0", curve_beta[0]),
        ("NSS_B1", curve_beta[1]),
        ("NSS_B2", curve_beta[2]),
        ("NSS_B3", curve_beta[3]),
        ("NSS_TAU1", tau1),
        ("NSS_TAU2", tau2),
        ("NSS_RMSE_PB", rmse_bp),
        ("R_T", rate_t),
        ("N_DIAS_HIST", len(returns)),
        ("Q_DIVIDENDOS", q_dividends),
        ("SIGMA_HIST", sigma_hist),
        ("SIGMA_EWMA", sigma_ewma),
        ("SIGMA_GARCH_T", sigma_garch),
        ("BS_PUT", put),
        ("BS_CALL", call),
        ("PARIDAD", parity),
        ("BIN_PUT", bin_put),
        ("MC_PUT", mc_put),
        ("MC_SE", mc_se),
        ("PUT_DELTA", put_delta),
        ("PUT_GAMMA", put_gamma),
        ("PUT_VEGA", put_vega),
        ("PROB_EJERCICIO", exercise_probability),
        ("BS_PUT_SIGMA_HIST", put_hist),
        ("BS_PUT_SIGMA_EWMA", put_ewma),
        ("PERDIDA_MAX_CUBIERTA", max_covered_loss),
        ("COLLAR_K_CALL", collar_strike),
        ("N_BONOS_VIGENTES", len(bonds)),
        ("VALOR_BONOS", bond_results[0]),
        ("DURACION_MOD", bond_results[1]),
        ("CONVEXIDAD", bond_results[2]),
        ("DV01", bond_results[3]),
        ("CAMBIO_SHOCK_REAL", bond_results[4]),
        ("CAMBIO_SHOCK_DURACION", bond_results[5]),
        ("CAMBIO_SHOCK_DUR_CONV", bond_results[6]),
    ]
    write_csv(BASE_DIR / "resultados_D5.csv", ("metrica", "valor"), metrics)
    write_csv(BASE_DIR / "calidad_tasas.csv", ("indicador", "valor"), rate_quality)
    print("Cálculo completado: resultados_D5.csv y calidad_tasas.csv.")


if __name__ == "__main__":
    main()
