from __future__ import annotations

import gc
import math
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
CHUNK_SIZE = 500_000


def fail(message: str) -> None:
    raise SystemExit(message)


def date_days(values: pd.Series, date_format: str, label: str) -> np.ndarray:
    parsed = pd.to_datetime(values, format=date_format, errors="coerce")
    if parsed.isna().any():
        fail(f"{label} contiene fechas inválidas.")
    return parsed.to_numpy(dtype="datetime64[D]").astype(np.int32)


def iso_day(value: str) -> int:
    try:
        return int(np.datetime64(value, "D").astype(np.int64))
    except (TypeError, ValueError):
        fail(f"Fecha inválida: {value!r}.")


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

    ticker_changes = int(
        (master.groupby("id")["ticker"].nunique() > 1).sum()
    )
    return issuer_ids, id_codes, intervals, ticker_changes


def read_prices(
    path: Path,
    date_column: str,
    ticker_column: str,
    price_column: str,
    date_format: str,
    separator: str,
    decimal: str,
    ticker_codes: dict[str, int],
    code_tickers: list[str],
):
    chunks: list[pd.DataFrame] = []
    date_chunks: list[np.ndarray] = []
    raw_rows = 0
    within_chunk_duplicates = 0
    columns = [date_column, ticker_column, price_column, "version"]

    try:
        reader = pd.read_csv(
            path,
            sep=separator,
            decimal=decimal,
            usecols=columns,
            dtype={
                date_column: "string",
                ticker_column: "string",
                price_column: np.float64,
                "version": np.int32,
            },
            chunksize=CHUNK_SIZE,
            low_memory=False,
        )
        for chunk in reader:
            raw_rows += len(chunk)
            if chunk[[date_column, ticker_column, price_column, "version"]].isna().any().any():
                fail(f"{path.name} contiene fechas, tickers, precios o versiones vacíos.")
            prices = chunk[price_column].to_numpy(dtype=np.float64)
            versions = chunk["version"].to_numpy(dtype=np.int32)
            if not np.isfinite(prices).all() or (prices <= 0).any() or (versions < 0).any():
                fail(f"{path.name} contiene precios o versiones inválidos.")

            days = date_days(chunk[date_column], date_format, path.name)
            date_chunks.append(np.unique(days))
            ticker_values = chunk[ticker_column]
            allocate_tickers(ticker_values, ticker_codes, code_tickers)
            codes = ticker_values.map(ticker_codes).to_numpy(dtype=np.int32)
            reduced = pd.DataFrame(
                {
                    "day": days,
                    "ticker_code": codes,
                    "price": prices,
                    "version": versions,
                }
            )
            reduced.sort_values(
                ["day", "ticker_code", "version"], kind="mergesort", inplace=True
            )
            before = len(reduced)
            reduced.drop_duplicates(["day", "ticker_code"], keep="last", inplace=True)
            within_chunk_duplicates += before - len(reduced)
            chunks.append(reduced)
    except FileNotFoundError:
        fail(f"No se encontró {path.name}.")
    except (ValueError, pd.errors.ParserError) as error:
        fail(f"No se pudo leer {path.name}: {error}")

    if not chunks:
        fail(f"{path.name} no contiene filas.")

    prices = pd.concat(chunks, ignore_index=True)
    del chunks
    prices.sort_values(
        ["day", "ticker_code", "version"], kind="mergesort", inplace=True
    )
    before = len(prices)
    prices.drop_duplicates(["day", "ticker_code"], keep="last", inplace=True)
    cross_chunk_duplicates = before - len(prices)
    gc.collect()

    calendar_days = np.unique(np.concatenate(date_chunks))
    del date_chunks
    return (
        prices[["day", "ticker_code", "price"]].reset_index(drop=True),
        raw_rows,
        within_chunk_duplicates + cross_chunk_duplicates,
        calendar_days,
    )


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
        ticker = code_tickers[ticker_code]
        spans = intervals.get(ticker)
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


def read_exits(path: Path, id_codes: dict[str, int]):
    exits = pd.read_csv(
        path,
        sep=";",
        decimal=",",
        dtype={"id": "string", "ultimo_dia": "string", "evento": "string"},
    )
    required = {"id", "ultimo_dia", "evento", "retorno_final"}
    if not required.issubset(exits.columns):
        fail("salidas_de_bolsa.csv no contiene las columnas esperadas.")
    if exits["id"].duplicated().any():
        fail("salidas_de_bolsa.csv contiene IDs duplicados.")
    unknown = ~exits["id"].astype(str).isin(id_codes)
    if unknown.any():
        fail("salidas_de_bolsa.csv contiene emisores ausentes del maestro.")
    returns = pd.to_numeric(exits["retorno_final"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(returns).all() or (returns < -1).any():
        fail("salidas_de_bolsa.csv contiene retornos finales inválidos.")
    exit_ids = exits["id"].astype(str).map(id_codes).to_numpy(dtype=np.int32)
    exit_days = np.asarray(
        [iso_day(value) for value in exits["ultimo_dia"].astype(str)], dtype=np.int32
    )
    return dict(zip(exit_ids.tolist(), exit_days.tolist())), dict(
        zip(exit_ids.tolist(), returns.tolist())
    )


def read_events(
    path: Path,
    ticker_codes: dict[str, int],
    code_tickers: list[str],
    intervals: dict[str, list[tuple[int, int, int]]],
    portfolio_ids: set[int],
):
    events = pd.read_csv(
        path,
        dtype={"ticker": "string", "fecha": "string", "tipo": "string"},
    )
    required = {"ticker", "fecha", "tipo", "valor"}
    if not required.issubset(events.columns) or events.empty:
        fail("eventos_corporativos.csv no contiene las columnas esperadas o está vacío.")
    if events[["ticker", "fecha", "tipo", "valor"]].isna().any().any():
        fail("eventos_corporativos.csv contiene campos vacíos.")
    values = pd.to_numeric(events["valor"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        fail("eventos_corporativos.csv contiene valores inválidos.")
    event_types = events["tipo"].str.upper()
    if not event_types.isin(["SPLIT", "DIVIDENDO"]).all():
        fail("eventos_corporativos.csv contiene un tipo de evento desconocido.")
    if ((event_types == "SPLIT") & (values <= 0)).any():
        fail("eventos_corporativos.csv contiene factores de split no positivos.")
    if ((event_types == "DIVIDENDO") & (values < 0)).any():
        fail("eventos_corporativos.csv contiene dividendos negativos.")

    days = date_days(events["fecha"], "%Y-%m-%d", path.name)
    allocate_tickers(events["ticker"], ticker_codes, code_tickers)
    codes = events["ticker"].map(ticker_codes).to_numpy(dtype=np.int32)
    mapped = pd.DataFrame(
        {"day": days, "ticker_code": codes, "event_type": event_types, "value": values}
    )
    mapped["id_code"] = resolve_ids(mapped, intervals, code_tickers)
    if (mapped["id_code"] < 0).any():
        fail("Hay eventos cuyo ticker no estaba vigente en maestro_emisores.csv.")

    portfolio_events = mapped["id_code"].isin(portfolio_ids)
    split_count = int((portfolio_events & (mapped["event_type"] == "SPLIT")).sum())
    dividend_count = int((portfolio_events & (mapped["event_type"] == "DIVIDENDO")).sum())
    mapped["split"] = np.where(mapped["event_type"] == "SPLIT", mapped["value"], 1.0)
    mapped["dividend"] = np.where(
        mapped["event_type"] == "DIVIDENDO", mapped["value"], 0.0
    )
    grouped = mapped.groupby(["id_code", "day"], as_index=False).agg(
        split=("split", "prod"), dividend=("dividend", "sum")
    )
    return grouped, split_count, dividend_count


def chi_square_survival(statistic: float, degrees: int) -> float:
    if not math.isfinite(statistic):
        return float("nan")
    statistic = max(0.0, statistic)
    if degrees == 1:
        return math.erfc(math.sqrt(statistic / 2.0))
    if degrees == 2:
        return math.exp(-statistic / 2.0)
    fail("Solo se implementan p-valores chi-cuadrado con 1 o 2 grados de libertad.")


def log_term(count: int, probability: float) -> float:
    if count == 0:
        return 0.0
    if probability <= 0:
        return float("-inf")
    return count * math.log(probability)


def binomial_log_likelihood(successes: int, failures: int, probability: float) -> float:
    return log_term(successes, probability) + log_term(failures, 1.0 - probability)


def kupiec(incidents: np.ndarray, alpha: float) -> tuple[float, float]:
    total = len(incidents)
    hits = int(incidents.sum())
    if total == 0:
        fail("No hay observaciones suficientes para el test de Kupiec.")
    null_ll = binomial_log_likelihood(hits, total - hits, 1.0 - alpha)
    observed_rate = hits / total
    unrestricted_ll = binomial_log_likelihood(
        hits, total - hits, observed_rate
    )
    lr = max(0.0, 2.0 * (unrestricted_ll - null_ll))
    return lr, chi_square_survival(lr, 1)


def christoffersen(
    incidents: np.ndarray, alpha: float
) -> tuple[float, float, float, float]:
    if len(incidents) < 2:
        fail("No hay observaciones suficientes para Christoffersen.")
    previous = incidents[:-1].astype(bool)
    current = incidents[1:].astype(bool)
    n00 = int((~previous & ~current).sum())
    n01 = int((~previous & current).sum())
    n10 = int((previous & ~current).sum())
    n11 = int((previous & current).sum())

    all_hits = n01 + n11
    all_trials = n00 + n01 + n10 + n11
    restricted_ll = binomial_log_likelihood(all_hits, all_trials - all_hits, all_hits / all_trials)

    ll0 = 0.0
    trials0 = n00 + n01
    if trials0:
        ll0 = binomial_log_likelihood(n01, n00, n01 / trials0)
    ll1 = 0.0
    trials1 = n10 + n11
    if trials1:
        ll1 = binomial_log_likelihood(n11, n10, n11 / trials1)
    independent_ll = ll0 + ll1
    lr_ind = max(0.0, 2.0 * (independent_ll - restricted_ll))

    lr_uc, _ = kupiec(incidents, alpha)
    lr_cc = lr_uc + lr_ind
    return (
        lr_ind,
        chi_square_survival(lr_ind, 1),
        lr_cc,
        chi_square_survival(lr_cc, 2),
    )


def run_risk_analysis(
    dates: np.ndarray,
    portfolio_returns: np.ndarray,
    market_returns: np.ndarray,
    start_day: int,
    alpha: float,
    window: int,
    decay: float,
    garch_alpha: float,
    garch_beta: float,
) -> None:
    date_numbers = dates.astype("datetime64[D]").astype(np.int64)
    start_index = int(np.searchsorted(date_numbers, start_day, side="left"))
    if start_index >= len(dates):
        fail("No hay días del fondo desde la fecha de inicio indicada.")
    sample_dates = dates[start_index:]
    returns = portfolio_returns[start_index:].astype(np.float64, copy=False)
    market = market_returns[start_index:].astype(np.float64, copy=False)
    losses = -returns
    n_days = len(returns)
    if n_days <= 2 * window:
        fail("La muestra debe tener más de dos ventanas para calcular todos los modelos.")
    if window < 2:
        fail("La ventana debe tener al menos dos días.")

    z = NormalDist().inv_cdf(alpha)
    normal_pdf = math.exp(-(z * z) / 2.0) / math.sqrt(2.0 * math.pi)
    var_hist = float(np.quantile(losses, alpha, method="linear"))
    es_hist = float(np.mean(losses[losses >= var_hist]))
    mean_return = float(np.mean(returns))
    std_return = float(np.std(returns, ddof=1))
    var_normal = -mean_return + std_return * z
    es_normal = -mean_return + std_return * normal_pdf / (1.0 - alpha)
    initial_variance = float(np.var(returns[:window], ddof=1))
    if not math.isfinite(initial_variance) or initial_variance <= 0:
        fail("La varianza de la primera ventana debe ser positiva y finita.")

    rm_variance = np.full(n_days, np.nan, dtype=np.float64)
    garch_variance = np.full(n_days, np.nan, dtype=np.float64)
    rm_variance[window] = initial_variance
    garch_variance[window] = initial_variance
    omega = (1.0 - garch_alpha - garch_beta) * initial_variance
    for index in range(window + 1, n_days):
        previous_return_sq = returns[index - 1] ** 2
        rm_variance[index] = (
            decay * rm_variance[index - 1] + (1.0 - decay) * previous_return_sq
        )
        garch_variance[index] = (
            omega
            + garch_alpha * previous_return_sq
            + garch_beta * garch_variance[index - 1]
        )
    rm_next_variance = decay * rm_variance[-1] + (1.0 - decay) * returns[-1] ** 2
    garch_next_variance = (
        omega + garch_alpha * returns[-1] ** 2 + garch_beta * garch_variance[-1]
    )

    bt_hist = np.full(n_days, np.nan)
    bt_es = np.full(n_days, np.nan)
    bt_normal = np.full(n_days, np.nan)
    bt_rm = np.full(n_days, np.nan)
    bt_garch = np.full(n_days, np.nan)
    bt_fhs = np.full(n_days, np.nan)
    standardized_losses = losses / np.sqrt(rm_variance)
    for index in range(window, n_days):
        window_losses = losses[index - window : index]
        window_returns = returns[index - window : index]
        historical_var = float(np.quantile(window_losses, alpha, method="linear"))
        bt_hist[index] = historical_var
        bt_es[index] = float(np.mean(window_losses[window_losses >= historical_var]))
        bt_normal[index] = (
            -float(np.mean(window_returns))
            + float(np.std(window_returns, ddof=1)) * z
        )
        bt_rm[index] = z * math.sqrt(rm_variance[index])
        bt_garch[index] = z * math.sqrt(garch_variance[index])
        if index >= 2 * window:
            standardized_window = standardized_losses[index - window : index]
            bt_fhs[index] = math.sqrt(rm_variance[index]) * float(
                np.quantile(standardized_window, alpha, method="linear")
            )

    test_start = window
    hist_incidents = losses[test_start:] > bt_hist[test_start:]
    normal_incidents = losses[test_start:] > bt_normal[test_start:]
    rm_incidents = losses[test_start:] > bt_rm[test_start:]
    garch_incidents = losses[test_start:] > bt_garch[test_start:]
    fhs_start = 2 * window
    fhs_incidents = losses[fhs_start:] > bt_fhs[fhs_start:]

    kupiec_lr, kupiec_p = kupiec(hist_incidents, alpha)
    christ_lr_ind, christ_p_ind, christ_lr_cc, christ_p_cc = christoffersen(
        hist_incidents, alpha
    )
    _, kupiec_p_rm = kupiec(rm_incidents, alpha)
    _, _, _, christ_p_cc_rm = christoffersen(rm_incidents, alpha)
    _, kupiec_p_garch = kupiec(garch_incidents, alpha)
    _, _, _, christ_p_cc_garch = christoffersen(garch_incidents, alpha)
    _, kupiec_p_fhs = kupiec(fhs_incidents, alpha)

    historical_hits = losses[test_start:] > bt_hist[test_start:]
    es_for_hits = bt_es[test_start:]
    hit_losses = losses[test_start:][historical_hits]
    hit_es = es_for_hits[historical_hits]
    z2 = float(np.sum(hit_losses / hit_es) / (len(hist_incidents) * (1.0 - alpha)) - 1.0)

    market_variance = float(np.var(market, ddof=1))
    if not math.isfinite(market_variance) or market_variance <= 0:
        fail("La varianza del índice de mercado no es positiva y finita.")
    beta = float(np.cov(returns, market, ddof=1)[0, 1] / market_variance)
    active_var = float(np.quantile(market - returns, alpha, method="linear"))
    accumulated_return = float(np.prod(1.0 + returns) - 1.0)
    market_accumulated_return = float(np.prod(1.0 + market) - 1.0)

    risk_metrics = [
        ("VAR_HIST", var_hist),
        ("ES_HIST", es_hist),
        ("VAR_NORMAL", var_normal),
        ("ES_NORMAL", es_normal),
        ("VAR_RM_SIGUIENTE", z * math.sqrt(rm_next_variance)),
        ("VAR_GARCH_SIGUIENTE", z * math.sqrt(garch_next_variance)),
        (
            "VAR_FHS_SIGUIENTE",
            math.sqrt(rm_next_variance)
            * float(
                np.quantile(
                    standardized_losses[n_days - window : n_days],
                    alpha,
                    method="linear",
                )
            ),
        ),
        ("N_DIAS", n_days),
        ("RET_ACUM", accumulated_return),
        ("BT_N_OBS", len(hist_incidents)),
        ("BT_INCUMPL_HIST", int(hist_incidents.sum())),
        ("BT_INCUMPL_NORMAL", int(normal_incidents.sum())),
        ("BT_INCUMPL_RM", int(rm_incidents.sum())),
        ("BT_INCUMPL_GARCH", int(garch_incidents.sum())),
        ("KUPIEC_LR", kupiec_lr),
        ("KUPIEC_PVALOR", kupiec_p),
        ("CHRIST_LR_IND", christ_lr_ind),
        ("CHRIST_PVALOR_IND", christ_p_ind),
        ("CHRIST_LR_CC", christ_lr_cc),
        ("CHRIST_PVALOR_CC", christ_p_cc),
        ("KUPIEC_PVALOR_RM", kupiec_p_rm),
        ("CHRIST_PVALOR_CC_RM", christ_p_cc_rm),
        ("KUPIEC_PVALOR_GARCH", kupiec_p_garch),
        ("CHRIST_PVALOR_CC_GARCH", christ_p_cc_garch),
        ("BT_N_OBS_FHS", len(fhs_incidents)),
        ("BT_INCUMPL_FHS", int(fhs_incidents.sum())),
        ("KUPIEC_PVALOR_FHS", kupiec_p_fhs),
        ("ES_BT_Z2", z2),
        ("RET_ACUM_MERCADO", market_accumulated_return),
        ("BETA_MERCADO", beta),
        ("VAR_HIST_ACTIVO", active_var),
    ]
    pd.DataFrame(risk_metrics, columns=["metrica", "valor"]).to_csv(
        BASE_DIR / "riesgo.csv", index=False, float_format="%.15g"
    )

    backtest = pd.DataFrame(
        {
            "fecha": np.datetime_as_string(sample_dates.astype("datetime64[D]"), unit="D"),
            "perdida": losses,
            "var_hist": bt_hist,
            "es_hist": bt_es,
            "var_normal": bt_normal,
            "var_rm": bt_rm,
            "var_garch": bt_garch,
            "var_fhs": bt_fhs,
            "incumpl_hist": np.where(np.isfinite(bt_hist), losses > bt_hist, np.nan),
            "incumpl_normal": np.where(
                np.isfinite(bt_normal), losses > bt_normal, np.nan
            ),
            "incumpl_rm": np.where(np.isfinite(bt_rm), losses > bt_rm, np.nan),
            "incumpl_garch": np.where(
                np.isfinite(bt_garch), losses > bt_garch, np.nan
            ),
            "incumpl_fhs": np.where(np.isfinite(bt_fhs), losses > bt_fhs, np.nan),
        }
    )
    backtest.iloc[window:].to_csv(
        BASE_DIR / "backtest.csv", index=False, float_format="%.15g"
    )


def main() -> None:
    if not (BASE_DIR / "cartera.csv").is_file():
        fail(
            "calculos_d4.py es un módulo interno y necesita cartera.csv. "
            "Ejecute herramienta_E3.py con carpeta_datos, RUT y carpeta_salida."
        )
    paths = {
        "master": BASE_DIR / "maestro_emisores.csv",
        "scl": BASE_DIR / "precios_SCL.csv",
        "nyc": BASE_DIR / "precios_NYC.csv",
        "fx": BASE_DIR / "tipo_cambio.csv",
        "events": BASE_DIR / "eventos_corporativos.csv",
        "portfolio": BASE_DIR / "cartera.csv",
        "parameters": BASE_DIR / "parametros_riesgo.csv",
    }
    exits_path = BASE_DIR / "salidas_de_bolsa.csv"
    for name, path in paths.items():
        if name != "all_portfolios" and not path.exists():
            fail(f"No se encontró {path.name}.")
    if not exits_path.exists():
        fail("No se encontró salidas_de_bolsa.csv.")

    ticker_codes: dict[str, int] = {}
    code_tickers: list[str] = []
    issuer_ids, id_codes, intervals, ticker_changes = read_master(
        paths["master"], ticker_codes, code_tickers
    )
    portfolio = pd.read_csv(paths["portfolio"], dtype={"id": "string"})
    if not {"id", "peso"}.issubset(portfolio.columns) or len(portfolio) != 20:
        fail("cartera.csv debe contener exactamente 20 filas con columnas id,peso.")
    if portfolio["id"].isna().any() or portfolio["id"].duplicated().any():
        fail("cartera.csv contiene IDs vacíos o duplicados.")
    weights = pd.to_numeric(portfolio["peso"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(weights).all() or (weights < 0).any():
        fail("cartera.csv contiene pesos inválidos.")
    if not np.isclose(weights.sum(), 1.0, atol=1e-8):
        fail("Los pesos de cartera.csv deben sumar 1.")
    unknown_portfolio_ids = ~portfolio["id"].astype(str).isin(id_codes)
    if unknown_portfolio_ids.any():
        fail("cartera.csv contiene emisores ausentes del maestro.")
    portfolio_ids = portfolio["id"].astype(str).map(id_codes).to_numpy(dtype=np.int32)
    portfolio_id_set = set(portfolio_ids.tolist())

    exits_file_days, exit_returns = read_exits(exits_path, id_codes)
    exit_day_by_id = np.full(len(issuer_ids), np.iinfo(np.int32).max, dtype=np.int32)
    for issuer, day in exits_file_days.items():
        exit_day_by_id[issuer] = day

    scl_prices, scl_rows, scl_duplicates, scl_dates = read_prices(
        paths["scl"],
        "fecha",
        "ticker",
        "cierre",
        "%d/%m/%Y",
        ";",
        ",",
        ticker_codes,
        code_tickers,
    )
    nyc_prices, nyc_rows, nyc_duplicates, nyc_dates = read_prices(
        paths["nyc"],
        "date",
        "ticker",
        "close",
        "%Y-%m-%d",
        ",",
        ".",
        ticker_codes,
        code_tickers,
    )
    calendar = np.unique(np.concatenate([scl_dates, nyc_dates])).astype(np.int32)
    del scl_dates, nyc_dates
    if len(calendar) == 0:
        fail("No se encontraron fechas de negociación.")

    fx = pd.read_csv(
        paths["fx"],
        sep=";",
        decimal=",",
        dtype={"fecha": "string", "clp_por_usd": np.float64},
    )
    if not {"fecha", "clp_por_usd"}.issubset(fx.columns) or fx.empty:
        fail("tipo_cambio.csv no contiene las columnas esperadas o está vacío.")
    fx_days = date_days(fx["fecha"], "%d-%m-%Y", paths["fx"].name)
    fx_values = fx["clp_por_usd"].to_numpy(dtype=np.float64)
    if not np.isfinite(fx_values).all() or (fx_values <= 0).any():
        fail("tipo_cambio.csv contiene valores inválidos.")
    fx_order = np.argsort(fx_days, kind="stable")
    fx_days, fx_values = fx_days[fx_order], fx_values[fx_order]
    if len(np.unique(fx_days)) != len(fx_days):
        fail("tipo_cambio.csv contiene más de un valor por fecha.")
    exact_fx_dates = np.isin(calendar, fx_days)
    missing_fx_days = int((~exact_fx_dates).sum())

    price_frames = []
    post_exit_rows = 0
    for prices, exchange in ((scl_prices, "SCL"), (nyc_prices, "NYC")):
        issuer_codes_for_rows = resolve_ids(prices, intervals, code_tickers)
        days = prices["day"].to_numpy(dtype=np.int32)
        matched = issuer_codes_for_rows >= 0
        row_exit_days = exit_day_by_id[np.maximum(issuer_codes_for_rows, 0)]
        after_exit = matched & (days > row_exit_days)
        post_exit_rows += int(after_exit.sum())
        keep = matched & ~after_exit
        accepted = prices.loc[keep, ["day", "price"]].copy()
        accepted["id_code"] = issuer_codes_for_rows[keep]
        if exchange == "SCL":
            fx_at_rows = np.searchsorted(fx_days, accepted["day"].to_numpy(), side="right") - 1
            if (fx_at_rows < 0).any():
                fail("Falta un tipo de cambio previo para precios de Santiago.")
            accepted["fx"] = fx_values[fx_at_rows]
        else:
            accepted["fx"] = 1.0
        price_frames.append(accepted)
        del prices, issuer_codes_for_rows, days, matched, row_exit_days, after_exit, keep, accepted
        gc.collect()
    del scl_prices, nyc_prices

    prices = pd.concat(price_frames, ignore_index=True)
    del price_frames
    if prices.duplicated(["id_code", "day"]).any():
        fail("Hay más de un precio diario para un mismo emisor después de mapear tickers.")

    events, split_count, dividend_count = read_events(
        paths["events"], ticker_codes, code_tickers, intervals, portfolio_id_set
    )
    prices = prices.merge(
        events, on=["id_code", "day"], how="left", validate="one_to_one"
    )
    prices["split"] = prices["split"].fillna(1.0)
    prices["dividend"] = prices["dividend"].fillna(0.0)
    prices.sort_values(["id_code", "day"], kind="mergesort", inplace=True)
    prices["usd_close"] = prices["price"] / prices["fx"]
    prices["usd_total_value"] = (
        prices["price"] * prices["split"] + prices["dividend"]
    ) / prices["fx"]
    prices["previous_usd_close"] = prices.groupby("id_code", sort=False)["usd_close"].shift()
    valid_previous = prices["previous_usd_close"].notna()
    prices["return"] = 0.0
    prices.loc[valid_previous, "return"] = (
        prices.loc[valid_previous, "usd_total_value"]
        / prices.loc[valid_previous, "previous_usd_close"]
        - 1.0
    )
    returns = prices[["day", "id_code", "return"]].copy()
    returns["has_ret"] = valid_previous.to_numpy()
    if not np.isfinite(returns["return"]).all() or (returns["return"] < -1).any():
        fail("Los retornos totales calculados contienen valores inválidos.")
    del prices, events
    gc.collect()

    date_indices = np.searchsorted(calendar, returns["day"].to_numpy(), side="left")
    market_total = np.bincount(
        date_indices,
        weights=returns["return"].to_numpy(dtype=np.float64),
        minlength=len(calendar),
    )
    market_count = np.bincount(
        date_indices[returns["has_ret"].to_numpy(dtype=bool)],
        minlength=len(calendar),
    ).astype(np.float64)
    portfolio_total = np.zeros(len(calendar), dtype=np.float64)
    portfolio_position = {int(issuer): i for i, issuer in enumerate(portfolio_ids)}
    for issuer, weight in zip(portfolio_ids, weights):
        issuer_rows = returns[returns["id_code"] == issuer]
        indices = np.searchsorted(calendar, issuer_rows["day"].to_numpy(), side="left")
        np.add.at(
            portfolio_total,
            indices,
            float(weight) * issuer_rows["return"].to_numpy(dtype=np.float64),
        )
    del date_indices

    for issuer, return_final in exit_returns.items():
        exit_day = exits_file_days[issuer]
        payout_index = int(np.searchsorted(calendar, exit_day, side="right"))
        if payout_index < len(calendar):
            market_total[payout_index] += return_final
            market_count[payout_index] += 1
            if issuer in portfolio_position:
                portfolio_total[payout_index] += (
                    weights[portfolio_position[issuer]] * return_final
                )
    market_returns = np.divide(
        market_total,
        market_count,
        out=np.zeros(len(calendar), dtype=np.float64),
        where=market_count > 0,
    )
    calendar_dates = calendar.astype("datetime64[D]")

    parameters = pd.read_csv(paths["parameters"])
    required_parameters = {
        "alfa",
        "ventana",
        "inicio",
        "lambda",
        "garch_alfa",
        "garch_beta",
    }
    if not required_parameters.issubset(parameters.columns) or len(parameters) != 1:
        fail("parametros_riesgo.csv debe tener una fila y todas las columnas esperadas.")
    try:
        alpha = float(parameters["alfa"].iloc[0])
        window = int(parameters["ventana"].iloc[0])
        start_day = iso_day(str(parameters["inicio"].iloc[0]))
        decay = float(parameters["lambda"].iloc[0])
        garch_alpha = float(parameters["garch_alfa"].iloc[0])
        garch_beta = float(parameters["garch_beta"].iloc[0])
    except (TypeError, ValueError, OverflowError):
        fail("parametros_riesgo.csv contiene parámetros no numéricos.")
    if not (
        0 < alpha < 1
        and window >= 2
        and 0 <= decay <= 1
        and garch_alpha >= 0
        and garch_beta >= 0
        and garch_alpha + garch_beta < 1
    ):
        fail("parametros_riesgo.csv contiene parámetros fuera de rango.")

    quality = [
        ("FILAS_SCL", scl_rows),
        ("FILAS_NYC", nyc_rows),
        ("DIAS_FONDO", len(calendar)),
        ("PARES_DUPLICADOS", scl_duplicates + nyc_duplicates),
        ("EMISORES_CON_CAMBIO_TICKER", ticker_changes),
        ("DIAS_FONDO_SIN_TC", missing_fx_days),
        ("FILAS_POST_SALIDA", post_exit_rows),
        ("SPLITS_CARTERA", split_count),
        ("DIVIDENDOS_CARTERA", dividend_count),
    ]
    pd.DataFrame(quality, columns=["indicador", "valor"]).to_csv(
        BASE_DIR / "calidad_datos.csv", index=False
    )
    run_risk_analysis(
        calendar_dates,
        portfolio_total,
        market_returns,
        start_day,
        alpha,
        window,
        decay,
        garch_alpha,
        garch_beta,
    )
    print("Cálculo completado. Archivos generados: riesgo.csv, calidad_datos.csv y backtest.csv.")


if __name__ == "__main__":
    main()
