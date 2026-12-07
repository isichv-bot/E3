from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
TRADING_DAYS = 252


def fail(message: str) -> None:
    raise SystemExit(message)


def iso_day(value: str) -> int:
    try:
        return int(np.datetime64(str(value).strip(), "D").astype(np.int64))
    except (TypeError, ValueError):
        fail(f"Fecha inválida: {value!r}.")


def parse_dates(values: pd.Series, date_formats: tuple[str, ...], label: str) -> np.ndarray:
    parsed = None
    for date_format in date_formats:
        candidate = pd.to_datetime(values, format=date_format, errors="coerce")
        if parsed is None:
            parsed = candidate
        else:
            parsed = parsed.fillna(candidate)
    if parsed.isna().any():
        fail(f"{label} contiene fechas inválidas.")
    return parsed.to_numpy(dtype="datetime64[D]").astype(np.int32)


def read_master():
    master = pd.read_csv(BASE_DIR / "maestro_emisores.csv", dtype="string")
    required = {"id", "ticker", "bolsa", "moneda", "desde", "hasta"}
    if not required.issubset(master.columns) or master.empty:
        fail("maestro_emisores.csv no contiene las columnas esperadas o está vacío.")
    if master[list(required)].isna().any().any():
        fail("maestro_emisores.csv contiene campos vacíos.")

    issuer_ids = sorted(master["id"].astype(str).unique())
    id_codes = {issuer: i for i, issuer in enumerate(issuer_ids)}
    ticker_codes: dict[str, int] = {}
    code_tickers: list[str] = []
    for ticker in pd.unique(master["ticker"]):
        ticker_codes[str(ticker)] = len(code_tickers)
        code_tickers.append(str(ticker))

    master["id_code"] = master["id"].astype(str).map(id_codes).astype(np.int32)
    master["ticker_code"] = master["ticker"].astype(str).map(ticker_codes).astype(np.int32)
    master["start"] = np.asarray([iso_day(v) for v in master["desde"]], dtype=np.int32)
    master["end"] = np.asarray([iso_day(v) for v in master["hasta"]], dtype=np.int32)

    intervals: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for row in master.itertuples(index=False):
        intervals[row.ticker].append((int(row.start), int(row.end), int(row.id_code)))
    for spans in intervals.values():
        spans.sort()
    return issuer_ids, id_codes, ticker_codes, code_tickers, intervals


def resolve_ids(prices: pd.DataFrame, intervals: dict, code_tickers: list[str]) -> np.ndarray:
    codes = prices["ticker_code"].to_numpy(dtype=np.int32)
    days = prices["day"].to_numpy(dtype=np.int32)
    result = np.full(len(prices), -1, dtype=np.int32)
    for ticker_code in np.unique(codes):
        spans = intervals.get(code_tickers[int(ticker_code)], [])
        if not spans:
            continue
        rows = np.flatnonzero(codes == ticker_code)
        starts = np.asarray([span[0] for span in spans], dtype=np.int32)
        ends = np.asarray([span[1] for span in spans], dtype=np.int32)
        ids = np.asarray([span[2] for span in spans], dtype=np.int32)
        selected = np.searchsorted(starts, days[rows], side="right") - 1
        valid = selected >= 0
        if valid.any():
            valid_indices = np.flatnonzero(valid)
            valid[valid_indices] &= days[rows[valid_indices]] <= ends[selected[valid_indices]]
        result[rows[valid]] = ids[selected[valid]]
    return result


def read_prices(path: Path, date_col: str, ticker_col: str, price_col: str,
                date_formats: tuple[str, ...], sep: str, decimal: str,
                ticker_codes: dict[str, int]):
    if not path.exists():
        fail(f"No se encontró {path.name}.")
    frame = pd.read_csv(path, sep=sep, decimal=decimal, dtype="string")
    required = {date_col, ticker_col, price_col, "version"}
    if not required.issubset(frame.columns) or frame.empty:
        fail(f"{path.name} no contiene las columnas esperadas o está vacío.")
    if frame[list(required)].isna().any().any():
        fail(f"{path.name} contiene campos vacíos.")

    days = parse_dates(frame[date_col], date_formats, path.name)
    price_text = frame[price_col].astype(str).str.strip().str.replace(".", "", regex=False).str.replace(",", ".", regex=False) if decimal == "," else frame[price_col].astype(str)
    prices = pd.to_numeric(price_text, errors="coerce").to_numpy(dtype=np.float64)
    versions = pd.to_numeric(frame["version"], errors="coerce").to_numpy(dtype=np.int32)
    tickers = frame[ticker_col].astype(str)
    if not np.isfinite(prices).all() or (prices <= 0).any() or (versions < 0).any():
        fail(f"{path.name} contiene precios o versiones inválidos.")
    for ticker in pd.unique(tickers):
        if ticker not in ticker_codes:
            ticker_codes[ticker] = len(ticker_codes)

    reduced = pd.DataFrame({
        "day": days,
        "ticker_code": tickers.map(ticker_codes).to_numpy(dtype=np.int32),
        "price": prices,
        "version": versions,
    })
    reduced.sort_values(["day", "ticker_code", "version"], inplace=True)
    reduced.drop_duplicates(["day", "ticker_code"], keep="last", inplace=True)
    return reduced


def read_fx():
    fx = pd.read_csv(BASE_DIR / "tipo_cambio.csv", sep=";", decimal=",", dtype="string")
    if not {"fecha", "clp_por_usd"}.issubset(fx.columns) or fx.empty:
        fail("tipo_cambio.csv no contiene las columnas esperadas o está vacío.")
    days = parse_dates(fx["fecha"], ("%d-%m-%Y",), "tipo_cambio.csv")
    fx_text = fx["clp_por_usd"].astype(str).str.strip().str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    values = pd.to_numeric(fx_text, errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values <= 0).any():
        fail("tipo_cambio.csv contiene valores inválidos.")
    order = np.argsort(days, kind="stable")
    days, values = days[order], values[order]
    if len(np.unique(days)) != len(days):
        fail("tipo_cambio.csv contiene más de un valor por fecha.")
    return days, values


def read_events(intervals: dict, ticker_codes: dict[str, int], code_tickers: list[str]):
    events = pd.read_csv(BASE_DIR / "eventos_corporativos.csv", dtype="string")
    required = {"ticker", "fecha", "tipo", "valor"}
    if not required.issubset(events.columns) or events.empty:
        fail("eventos_corporativos.csv no contiene las columnas esperadas o está vacío.")
    days = parse_dates(events["fecha"], ("%Y-%m-%d",), "eventos_corporativos.csv")
    values = pd.to_numeric(events["valor"], errors="coerce").to_numpy(dtype=np.float64)
    event_types = events["tipo"].str.upper()
    if not np.isfinite(values).all() or not event_types.isin(["SPLIT", "DIVIDENDO"]).all():
        fail("eventos_corporativos.csv contiene valores o tipos de evento inválidos.")
    for ticker in pd.unique(events["ticker"]):
        if str(ticker) not in ticker_codes:
            ticker_codes[str(ticker)] = len(code_tickers)
            code_tickers.append(str(ticker))
    mapped = pd.DataFrame({
        "day": days,
        "ticker_code": events["ticker"].astype(str).map(ticker_codes).to_numpy(dtype=np.int32),
        "event_type": event_types.to_numpy(),
        "value": values,
    })
    mapped["id_code"] = resolve_ids(mapped, intervals, code_tickers)
    if (mapped["id_code"] < 0).any():
        fail("Hay eventos cuyo ticker no estaba vigente en maestro_emisores.csv.")
    mapped["split"] = np.where(mapped["event_type"] == "SPLIT", mapped["value"], 1.0)
    mapped["dividend"] = np.where(mapped["event_type"] == "DIVIDENDO", mapped["value"], 0.0)
    return mapped.groupby(["id_code", "day"], as_index=False).agg(
        split=("split", "prod"), dividend=("dividend", "sum")
    )


def read_exits(id_codes: dict[str, int]):
    exits = pd.read_csv(
        BASE_DIR / "salidas_de_bolsa.csv", sep=";", decimal=",", dtype="string"
    )
    required = {"id", "ultimo_dia", "evento", "retorno_final"}
    if not required.issubset(exits.columns) or exits.empty:
        fail("salidas_de_bolsa.csv no contiene las columnas esperadas o está vacío.")
    if exits["id"].duplicated().any():
        fail("salidas_de_bolsa.csv contiene IDs duplicados.")
    if (~exits["id"].astype(str).isin(id_codes)).any():
        fail("salidas_de_bolsa.csv contiene emisores ausentes del maestro.")
    exit_text = exits["retorno_final"].astype(str).str.strip().str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    final_returns = pd.to_numeric(exit_text, errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(final_returns).all() or (final_returns < -1).any():
        fail("salidas_de_bolsa.csv contiene retornos finales inválidos.")
    exit_days = np.asarray([iso_day(v) for v in exits["ultimo_dia"]], dtype=np.int32)
    issuer_codes = exits["id"].astype(str).map(id_codes).to_numpy(dtype=np.int32)
    return dict(zip(issuer_codes.tolist(), exit_days.tolist())), dict(zip(issuer_codes.tolist(), final_returns.tolist()))


def build_returns(start_day: int):
    issuer_ids, id_codes, ticker_codes, code_tickers, intervals = read_master()
    portfolio = pd.read_csv(BASE_DIR / "cartera.csv", dtype={"id": "string"})
    if not {"id", "peso"}.issubset(portfolio.columns) or len(portfolio) != 20:
        fail("cartera.csv debe contener exactamente 20 filas con columnas id,peso.")
    if portfolio["id"].isna().any() or portfolio["id"].duplicated().any():
        fail("cartera.csv contiene IDs vacíos o duplicados.")
    weights = pd.to_numeric(portfolio["peso"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(weights).all() or (weights < 0).any() or not np.isclose(weights.sum(), 1.0, atol=1e-8):
        fail("cartera.csv contiene pesos inválidos.")
    if (~portfolio["id"].astype(str).isin(id_codes)).any():
        fail("cartera.csv contiene emisores ausentes del maestro.")
    portfolio_codes = portfolio["id"].astype(str).map(id_codes).to_numpy(dtype=np.int32)
    weight_by_id = dict(zip(portfolio_codes.tolist(), weights.tolist()))
    portfolio_ids = set(portfolio_codes.tolist())

    scl = read_prices(BASE_DIR / "precios_SCL.csv", "fecha", "ticker", "cierre",
                      ("%d/%m/%Y",), ";", ",", ticker_codes)
    nyc = read_prices(BASE_DIR / "precios_NYC.csv", "date", "ticker", "close",
                      ("%Y-%m-%d",), ",", ".", ticker_codes)
    scl_calendar = np.unique(scl["day"].to_numpy(dtype=np.int32))
    nyc_calendar = np.unique(nyc["day"].to_numpy(dtype=np.int32))
    calendar = np.unique(np.concatenate([scl_calendar, nyc_calendar])).astype(np.int32)
    if len(calendar) == 0:
        fail("No se encontraron fechas de negociación.")

    fx_days, fx_values = read_fx()
    exit_days, exit_returns = read_exits(id_codes)
    exit_day_by_id = np.full(len(issuer_ids), np.iinfo(np.int32).max, dtype=np.int32)
    for issuer, day in exit_days.items():
        exit_day_by_id[issuer] = day

    frames = []
    for prices, exchange in ((scl, "SCL"), (nyc, "NYC")):
        issuer_codes = resolve_ids(prices, intervals, code_tickers)
        days = prices["day"].to_numpy(dtype=np.int32)
        matched = issuer_codes >= 0
        keep = matched & (days <= exit_day_by_id[np.maximum(issuer_codes, 0)])
        accepted = prices.loc[keep, ["day", "price"]].copy()
        accepted["id_code"] = issuer_codes[keep]
        if exchange == "SCL":
            fx_index = np.searchsorted(fx_days, accepted["day"].to_numpy(dtype=np.int32), side="right") - 1
            if (fx_index < 0).any():
                fail("Falta un tipo de cambio previo para precios de Santiago.")
            accepted["fx"] = fx_values[fx_index]
        else:
            accepted["fx"] = 1.0
        frames.append(accepted)

    prices = pd.concat(frames, ignore_index=True)
    if prices.duplicated(["id_code", "day"]).any():
        fail("Hay más de un precio diario por emisor.")
    events = read_events(intervals, ticker_codes, code_tickers)
    prices = prices.merge(events, on=["id_code", "day"], how="left", validate="one_to_one")
    prices["split"] = prices["split"].fillna(1.0)
    prices["dividend"] = prices["dividend"].fillna(0.0)
    prices.sort_values(["id_code", "day"], inplace=True)
    prices["usd_close"] = prices["price"] / prices["fx"]
    prices["usd_total_value"] = (prices["price"] * prices["split"] + prices["dividend"]) / prices["fx"]
    prices["previous"] = prices.groupby("id_code", sort=False)["usd_close"].shift()
    valid = prices["previous"].notna()
    prices["return"] = 0.0
    prices.loc[valid, "return"] = prices.loc[valid, "usd_total_value"] / prices.loc[valid, "previous"] - 1.0
    if not np.isfinite(prices["return"]).all() or (prices["return"] < -1).any():
        fail("Los retornos totales calculados contienen valores inválidos.")

    market_total = np.bincount(
        np.searchsorted(calendar, prices["day"].to_numpy(dtype=np.int32), side="left"),
        weights=prices["return"].to_numpy(dtype=np.float64),
        minlength=len(calendar),
    )
    market_count = np.bincount(
        np.searchsorted(
            calendar,
            prices.loc[valid, "day"].to_numpy(dtype=np.int32),
            side="left",
        ),
        minlength=len(calendar),
    ).astype(np.float64)
    portfolio_total = np.zeros(len(calendar), dtype=np.float64)
    portfolio_position = {issuer: i for i, issuer in enumerate(portfolio_codes)}
    for issuer, weight in weight_by_id.items():
        rows = prices.loc[prices["id_code"] == issuer]
        indices = np.searchsorted(calendar, rows["day"].to_numpy(dtype=np.int32), side="left")
        np.add.at(portfolio_total, indices, weight * rows["return"].to_numpy(dtype=np.float64))

    for issuer, final_return in exit_returns.items():
        payout = int(np.searchsorted(calendar, exit_days[issuer], side="right"))
        if payout < len(calendar):
            market_total[payout] += final_return
            market_count[payout] += 1
            if issuer in portfolio_position:
                portfolio_total[payout] += weights[portfolio_position[issuer]] * final_return

    market = np.divide(market_total, market_count, out=np.zeros(len(calendar)), where=market_count > 0)
    left = int(np.searchsorted(calendar, start_day, side="left"))
    right = len(calendar)
    if left >= right:
        fail("No hay días del fondo desde la fecha de inicio indicada.")
    return calendar[left:right], portfolio_total[left:right], market[left:right]


def nw_lags(n: int) -> int:
    return int(math.floor(4 * (n / 100) ** (2 / 9)))


def nw_mean_long_run_variance(values: np.ndarray, mean: float, lag_count: int) -> float:
    centered = values - mean
    n = len(centered)
    variance = float(np.dot(centered, centered) / n)
    for lag in range(1, lag_count + 1):
        weight = 1.0 - lag / (lag_count + 1.0)
        covariance = float(np.dot(centered[lag:], centered[:-lag]) / n)
        variance += 2.0 * weight * covariance
    return variance


def nw_regression(x: np.ndarray, residuals: np.ndarray, lag_count: int) -> np.ndarray:
    n = len(residuals)
    bread_inverse = np.linalg.inv(x.T @ x)
    meat = np.zeros((2, 2), dtype=np.float64)
    for i in range(n):
        vi = residuals[i] * x[i]
        meat += np.outer(vi, vi)
    for lag in range(1, lag_count + 1):
        weight = 1.0 - lag / (lag_count + 1.0)
        for i in range(lag, n):
            vi = residuals[i] * x[i]
            vj = residuals[i - lag] * x[i - lag]
            meat += weight * (np.outer(vi, vj) + np.outer(vj, vi))
    covariance = bread_inverse @ meat @ bread_inverse
    return np.sqrt(np.diag(covariance))


def kupiec_pvalue(incidents: np.ndarray, confidence: float) -> float:
    n = len(incidents)
    hits = int(incidents.sum())
    if n == 0:
        fail("No hay observaciones fuera de muestra.")
    observed = hits / n

    def ll(count: int, probability: float) -> float:
        if probability <= 0 or probability >= 1:
            return 0.0 if count == 0 else -float("inf")
        successes = count
        failures = n - count
        return successes * math.log(probability) + failures * math.log1p(-probability)

    null_ll = ll(hits, 1.0 - confidence)
    alt_ll = ll(hits, observed)
    lr = max(0.0, 2.0 * (alt_ll - null_ll))
    if not math.isfinite(lr):
        fail("No se pudo calcular el test de Kupiec.")
    return math.erfc(math.sqrt(lr / 2.0))


def garch_variance(returns: np.ndarray, s0: float, alpha: float, beta: float) -> tuple[np.ndarray, float]:
    omega = (1.0 - alpha - beta) * s0
    variance = np.empty(len(returns), dtype=np.float64)
    variance[0] = s0
    log_likelihood = -0.5 * (math.log(2.0 * math.pi) + math.log(s0) + returns[0] ** 2 / s0)
    for i in range(1, len(returns)):
        variance[i] = omega + alpha * returns[i - 1] ** 2 + beta * variance[i - 1]
        log_likelihood += -0.5 * (
            math.log(2.0 * math.pi) + math.log(variance[i]) + returns[i] ** 2 / variance[i]
        )
    return variance, log_likelihood


def main() -> None:
    if not (BASE_DIR / "cartera.csv").is_file():
        fail(
            "calculos_d6.py es un módulo interno y necesita cartera.csv. "
            "Ejecute herramienta_E3.py con carpeta_datos, RUT y carpeta_salida."
        )
    parameters = pd.read_csv(BASE_DIR / "parametros_D6.csv")
    required = {"inicio", "fin_estimacion", "alfa", "ventana", "lambda",
                "garch_alfa_d4", "garch_beta_d4"}
    if len(parameters) != 1 or not required.issubset(parameters.columns):
        fail("parametros_D6.csv debe tener una fila y todas las columnas esperadas.")
    row = parameters.iloc[0]
    try:
        start_day = iso_day(str(row["inicio"]))
        end_day = iso_day(str(row["fin_estimacion"]))
        var_alpha = float(row["alfa"])
        window = int(row["ventana"])
        decay = float(row["lambda"])
        garch_alpha_d4 = float(row["garch_alfa_d4"])
        garch_beta_d4 = float(row["garch_beta_d4"])
    except (TypeError, ValueError, OverflowError):
        fail("parametros_D6.csv contiene parámetros no numéricos.")
    if not (0 < var_alpha < 1 and window >= 2 and 0 < decay <= 1):
        fail("parametros_D6.csv contiene parámetros fuera de rango.")

    dates, portfolio_returns, market_returns = build_returns(start_day)
    if end_day not in dates:
        fail("fin_estimacion no coincide con un día del panel.")
    end_index = int(np.searchsorted(dates, end_day, side="left"))
    if end_index < 2:
        fail("La muestra dentro de muestra no tiene suficientes observaciones.")

    is_returns = portfolio_returns[:end_index + 1]
    is_market = market_returns[:end_index + 1]
    oos_returns = portfolio_returns[end_index + 1:]
    oos_market = market_returns[end_index + 1:]
    if len(oos_returns) == 0:
        fail("No hay observaciones fuera de muestra.")

    tbill = pd.read_csv(BASE_DIR / "tbill_3m.csv")
    if not {"DATE", "DTB3"}.issubset(tbill.columns):
        fail("tbill_3m.csv no contiene las columnas DATE y DTB3.")
    tbill_days = parse_dates(tbill["DATE"], ("%m/%d/%Y", "%Y-%m-%d"), "tbill_3m.csv")
    raw_tbill = tbill["DTB3"].astype(str).str.strip().str.replace(",", ".", regex=False)
    raw_tbill = raw_tbill.mask(raw_tbill.str.lower().isin(["", ".", "nan", "na", "null"]))
    tbill_values = pd.to_numeric(raw_tbill, errors="coerce").to_numpy(dtype=np.float64)
    missing_tbill_rows = int((~np.isfinite(tbill_values)).sum())
    valid_tbill = np.isfinite(tbill_values)
    unique_valid_days = np.unique(tbill_days[valid_tbill])
    valid_values = {}
    for day, value in zip(tbill_days[valid_tbill], tbill_values[valid_tbill]):
        valid_values[int(day)] = float(value)
    tbill_days_valid = np.asarray(sorted(valid_values), dtype=np.int32)
    tbill_values_valid = np.asarray([valid_values[int(day)] for day in tbill_days_valid], dtype=np.float64)

    all_dates = dates
    rf = np.empty(len(all_dates), dtype=np.float64)
    rf_annual_pct = np.empty(len(all_dates), dtype=np.float64)
    exact_missing = np.zeros(len(all_dates), dtype=bool)
    for i, day in enumerate(all_dates):
        pos = int(np.searchsorted(tbill_days_valid, int(day), side="right") - 1)
        if pos >= 0:
            rf_annual_pct[i] = tbill_values_valid[pos]
            rf[i] = tbill_values_valid[pos] / 100.0 / TRADING_DAYS
        else:
            rf[i] = np.nan
            rf_annual_pct[i] = np.nan
        exact_missing[i] = int(day) not in valid_values

    if np.isnan(rf).any():
        fail("Hay días del fondo sin una cotización T-bill previa válida.")
    is_rf = rf[:end_index + 1]
    excess = is_returns - is_rf
    market_excess = is_market - is_rf
    n = len(excess)

    excess_mean = float(np.mean(excess))
    excess_std = float(np.std(excess, ddof=1))
    t_classic = excess_mean / (excess_std / math.sqrt(n))
    lag_count = nw_lags(n)
    mean_nw_var = nw_mean_long_run_variance(excess, excess_mean, lag_count)
    t_nw = excess_mean / math.sqrt(mean_nw_var / n)

    x = np.column_stack([np.ones(n), market_excess])
    y = excess
    beta_coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
    residuals = y - x @ beta_coefficients
    alfa = float(beta_coefficients[0])
    beta = float(beta_coefficients[1])
    alfa_annual = TRADING_DAYS * alfa
    residual_var = float(residuals @ residuals / (n - 2))
    classical_cov = residual_var * np.linalg.inv(x.T @ x)
    t_alfa_classic = alfa / math.sqrt(classical_cov[0, 0])
    nw_se = nw_regression(x, residuals, lag_count)
    t_alfa_nw = alfa / nw_se[0]
    t_beta_nw = beta / nw_se[1]

    s0 = float(np.var(is_returns, ddof=1))
    if not np.isfinite(s0) or s0 <= 0:
        fail("La varianza muestral dentro de muestra no es positiva.")
    best_alpha = None
    best_beta = None
    best_logver = -np.inf
    for alpha_grid in range(1, 31):
        alpha = alpha_grid / 100.0
        for beta_grid in range(50, 99):
            beta_garch = beta_grid / 100.0
            if alpha + beta_garch >= 0.995:
                continue
            _, logver = garch_variance(is_returns, s0, alpha, beta_garch)
            if logver > best_logver:
                best_logver = logver
                best_alpha = alpha
                best_beta = beta_garch
    persistence = best_alpha + best_beta
    life_mean = math.log(0.5) / math.log(persistence)

    _, logver_d4 = garch_variance(is_returns, s0, garch_alpha_d4, garch_beta_d4)
    rm_variance = np.empty(len(is_returns), dtype=np.float64)
    rm_variance[0] = s0
    logver_rm = -0.5 * (math.log(2.0 * math.pi) + math.log(s0) + is_returns[0] ** 2 / s0)
    omega_rm = 1.0 - decay
    for i in range(1, len(is_returns)):
        rm_variance[i] = decay * rm_variance[i - 1] + omega_rm * is_returns[i - 1] ** 2
        logver_rm += -0.5 * (
            math.log(2.0 * math.pi) + math.log(rm_variance[i])
            + is_returns[i] ** 2 / rm_variance[i]
        )

    all_panel_returns = portfolio_returns
    hist_forecasts = np.empty(len(oos_returns), dtype=np.float64)
    rm_forecasts = np.empty(len(oos_returns), dtype=np.float64)
    garch_forecasts = np.empty(len(oos_returns), dtype=np.float64)
    garch_omega = (1.0 - best_alpha - best_beta) * s0
    oos_start = end_index + 1

    rm_full = np.empty(len(all_panel_returns), dtype=np.float64)
    rm_full[0] = s0
    garch_full = np.empty(len(all_panel_returns), dtype=np.float64)
    garch_full[0] = s0
    for i in range(1, len(all_panel_returns)):
        rm_full[i] = decay * rm_full[i - 1] + (1.0 - decay) * all_panel_returns[i - 1] ** 2
        garch_full[i] = (
            garch_omega
            + best_alpha * all_panel_returns[i - 1] ** 2
            + best_beta * garch_full[i - 1]
        )

    for j in range(len(oos_returns)):
        t = oos_start + j
        hist_sample = all_panel_returns[max(0, t - window):t]
        hist_forecasts[j] = float(np.var(hist_sample, ddof=1))
        rm_forecasts[j] = rm_full[t]
        garch_forecasts[j] = garch_full[t]

    qlike_hist = float(np.mean(np.log(hist_forecasts) + oos_returns ** 2 / hist_forecasts))
    qlike_rm = float(np.mean(np.log(rm_forecasts) + oos_returns ** 2 / rm_forecasts))
    qlike_garch = float(np.mean(np.log(garch_forecasts) + oos_returns ** 2 / garch_forecasts))
    qlike_values = [qlike_hist, qlike_rm, qlike_garch]
    best_model = int(np.argmin(qlike_values) + 1)

    z_alpha = NormalDist().inv_cdf(var_alpha)
    incidents = (-oos_returns) > z_alpha * np.sqrt(garch_forecasts)
    incidences_count = int(incidents.sum())
    kupiec_p = kupiec_pvalue(incidents, var_alpha)

    garch_next = garch_omega + best_alpha * all_panel_returns[-1] ** 2 + best_beta * garch_full[-1]
    vol_next = math.sqrt(garch_next * TRADING_DAYS)

    rf_is_missing_exact = int(exact_missing[:end_index + 1].sum())
    rf_all_missing_exact = int(exact_missing.sum())
    rf_average_pct = float(np.mean(rf_annual_pct[:end_index + 1]))

    results = [
        ("N_IS", n),
        ("MEDIA_EXCESO", excess_mean),
        ("T_CLASICO", t_classic),
        ("NW_LAGS", lag_count),
        ("T_NW", t_nw),
        ("ALFA_ANUAL", alfa_annual),
        ("BETA", beta),
        ("T_ALFA_CLASICO", t_alfa_classic),
        ("T_ALFA_NW", t_alfa_nw),
        ("T_BETA_NW", t_beta_nw),
        ("GARCH_ALFA", best_alpha),
        ("GARCH_BETA", best_beta),
        ("GARCH_PERSISTENCIA", persistence),
        ("GARCH_VIDA_MEDIA", life_mean),
        ("GARCH_LOGVER", best_logver),
        ("LOGVER_D4", logver_d4),
        ("LOGVER_RM", logver_rm),
        ("N_OOS", len(oos_returns)),
        ("QLIKE_HIST", qlike_hist),
        ("QLIKE_EWMA", qlike_rm),
        ("QLIKE_GARCH", qlike_garch),
        ("MEJOR_MODELO", best_model),
        ("INCUMPL_GARCH_OOS", incidences_count),
        ("KUPIEC_PVALOR_GARCH_OOS", kupiec_p),
        ("VOL_GARCH_SIGUIENTE", vol_next),
    ]
    pd.DataFrame(results, columns=["metrica", "valor"]).to_csv(
        BASE_DIR / "resultados_D6.csv", index=False, float_format="%.15g"
    )

    quality = [
        ("FILAS_TBILL", len(tbill)),
        ("TBILL_FALTANTES", missing_tbill_rows),
        ("DIAS_FONDO_SIN_TBILL", rf_all_missing_exact),
        ("RF_PROMEDIO_PCT", rf_average_pct),
    ]
    pd.DataFrame(quality, columns=["indicador", "valor"]).to_csv(
        BASE_DIR / "calidad_D6.csv", index=False, float_format="%.15g"
    )
    print("Cálculo completado: resultados_D6.csv y calidad_D6.csv.")


if __name__ == "__main__":
    main()
