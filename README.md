# fetch_macro_bias.py
Fuer den Daily bias nach Trading Marcros
#!/usr/bin/env python3
"""
===============================================================================
TRADING GLOBAL MACRO MARKETS — VOLLAUTOMATISCHE TAGES-BIAS PIPELINE
===============================================================================
Zielgruppe:   NAS100 / QQQ / MNQ1 Daytrader
Output:       bias_latest.json (kompatibel mit MacroBiasApp.jsx)
Datenquellen:
  - Yahoo Finance (yfinance): NQ=F, QQQ, ^NDX, ^VIX, HYG, LQD, ^TNX, HG=F, GC=F
  - FRED (öffentliche CSV-Feeds, KEIN API-Key nötig):
      * DFII10      -> 10-Year TIPS Real Yield (Kapitel 8.3)
      * THREEFYTP10 -> Kim-Wright 10Y Term Premium (Kapitel 8.3)
      * WRESBAL     -> Fed Bank Reserves, wöchentlich (Kapitel 8.5)
      * BAMLH0A0HYM2-> US High Yield OAS Spread (Kapitel 11.9 Credit Canary)

Einmaliges Cloud-Setup (GitHub Actions):
  python fetch_macro_bias.py --setup-github

Manueller Testlauf:
  python fetch_macro_bias.py
===============================================================================
"""

import argparse
import datetime as dt
import json
import math
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import numpy as np
    import pandas as pd
    import yfinance as yf
except ImportError as exc:
    print(
        f"[FEHLER] Fehlende Python-Bibliothek: {exc}\n"
        "Bitte zuerst installieren: pip install yfinance pandas numpy"
    )
    sys.exit(1)

# =============================================================================
# 1. KONFIGURATION & FOMC-KALENDER
# =============================================================================
OUTPUT_JSON_PATH = Path("bias_latest.json")

# Bekannte FOMC-Entscheidungstage (Tag 2 der Sitzung, YYYY-MM-DD)
FOMC_DATES = {
    # 2026
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17",
    "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
    # 2027 (vorläufige Standard-Termine)
    "2027-01-27", "2027-03-17", "2027-04-28", "2027-06-16",
    "2027-07-28", "2027-09-15", "2027-10-27", "2027-12-08",
}

# Eingebettetes GitHub-Actions-Workflow-Template für vollautomatischen Betrieb
GITHUB_WORKFLOW_YAML = """name: Daily Macro Bias Pipeline (NAS100 / QQQ / MNQ1)

on:
  schedule:
    # Läuft Mo-Fr um 06:30 UTC (07:30 CET / 08:30 CEST) und 13:30 UTC (14:30 CET / vor NY-Open)
    - cron: '30 6 * * 1-5'
    - cron: '30 13 * * 1-5'
  workflow_dispatch: # Erlaubt jederzeit manuellen Start per Klick in GitHub

permissions:
  contents: write

jobs:
  update-bias:
    runs-on: ubuntu-latest
    steps:
      - name: Repository auschecken
        uses: actions/checkout@v4

      - name: Python 3.11 einrichten
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'

      - name: Abhängigkeiten installieren
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt

      - name: Makro-Daten abrufen & bias_latest.json erzeugen
        env:
          TELEGRAM_BOT_TOKEN: ${{ secrets.TELEGRAM_BOT_TOKEN }}
          TELEGRAM_CHAT_ID: ${{ secrets.TELEGRAM_CHAT_ID }}
        run: python fetch_macro_bias.py

      - name: Aktualisierte JSON ins Repo committen
        run: |
          git config --local user.email "action@github.com"
          git config --local user.name "Macro Bias Bot"
          git add bias_latest.json
          git diff --staged --quiet || git commit -m "chore: update daily macro bias $(date -u +'%Y-%m-%d %H:%M UTC')"
          git push
"""

REQUIREMENTS_TXT = """yfinance>=0.2.40
pandas>=2.0.0
numpy>=1.24.0
"""


# =============================================================================
# 2. DATEN-ABRUF (YAHOO FINANCE & FRED CSV OHNE API-KEY)
# =============================================================================
def fetch_yf_history(symbol: str, period: str = "1y") -> pd.DataFrame:
    """
    Lädt historische Tagesdaten eines Tickers über yfinance mit Fehlerbehandlung.
    """
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, auto_adjust=True)
        if df is None or df.empty:
            raise ValueError(f"Leere Daten für {symbol}")
        return df.dropna(subset=["Close"])
    except Exception as exc:
        print(f"[WARNUNG] Yahoo Finance Abruf für {symbol} fehlgeschlagen: {exc}")
        return pd.DataFrame()


def fetch_fred_csv(series_id: str) -> pd.Series:
    """
    Lädt eine Zeitreihe direkt über die öffentliche FRED-CSV-URL (kein API-Key nötig).
    Gibt eine bereinigte Pandas Series mit DatetimeIndex zurück.
    """
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (MacroBiasBot/1.0)"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            df = pd.read_csv(resp)
        if df.shape[1] < 2:
            raise ValueError(f"Unerwartetes CSV-Format für {series_id}")

        date_col, val_col = df.columns[0], df.columns[1]
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
        df = df.dropna(subset=[date_col, val_col]).set_index(date_col)
        return df[val_col].sort_index()
    except Exception as exc:
        print(f"[WARNUNG] FRED Abruf für {series_id} fehlgeschlagen: {exc}")
        return pd.Series(dtype=float)


# =============================================================================
# 3. KENNZAHLEN-BERECHNUNG NACH WILLER & SAUNDERS
# =============================================================================
def detect_event_day(today: dt.date) -> str:
    """
    Erkennt automatisch FOMC-Tage und NFP-Tage (erster Freitag im Monat).
    """
    iso = today.isoformat()
    if iso in FOMC_DATES:
        return "fomc"
    # Erster Freitag im Monat (weekday == 4 und Tag 1..7) -> NFP
    if today.weekday() == 4 and 1 <= today.day <= 7:
        return "nfp"
    return "none"


def compute_realized_vol_1m(close_series: pd.Series, window: int = 21) -> float:
    """
    Berechnet die annualisierte 1-Monats-Realized-Volatility (21 Handelstage) in %.
    Basis für das Volatility Risk Premium (VRP = VIX - RV1M, Kapitel 9.2).
    """
    if len(close_series) < window + 2:
        return 15.0
    log_ret = np.log(close_series / close_series.shift(1)).dropna()
    rv = float(log_ret.tail(window).std() * math.sqrt(252) * 100.0)
    return round(rv, 2)


def compute_200dma_distance(close_series: pd.Series) -> float:
    """
    Berechnet den prozentualen Abstand zum 200-Tage-Durchschnitt (Kapitel 8.8).
    """
    if len(close_series) < 200:
        if len(close_series) < 20:
            return 0.0
        ma = float(close_series.mean())
    else:
        ma = float(close_series.tail(200).mean())
    last = float(close_series.iloc[-1])
    return round(((last - ma) / ma) * 100.0, 2)


def compute_credit_canary(
    hy_oas: pd.Series, hyg_df: pd.DataFrame, lqd_df: pd.DataFrame
) -> Tuple[bool, str]:
    """
    Prüft den 'Credit Canary' (Kapitel 11.9):
    1. Primär: US High Yield OAS (BAMLH0A0HYM2) heute weiter als vor 6 Monaten
       ODER Anstieg > 25 Bp in den letzten 20 Handelstagen.
    2. Fallback: HYG/LQD-Ratio fällt unter seinen 55-DMA.
    """
    if len(hy_oas) >= 130:
        latest = float(hy_oas.iloc[-1])
        six_m_ago = float(hy_oas.iloc[-126])
        one_m_ago = float(hy_oas.iloc[-21])
        chg_6m_bps = (latest - six_m_ago) * 100.0
        chg_1m_bps = (latest - one_m_ago) * 100.0
        widening = (chg_6m_bps > 15.0) or (chg_1m_bps > 25.0)
        detail = f"HY-OAS {latest:.2f}% (1M: {chg_1m_bps:+.0f} Bp, 6M: {chg_6m_bps:+.0f} Bp)"
        return widening, detail

    if not hyg_df.empty and not lqd_df.empty:
        joined = pd.concat(
            [hyg_df["Close"].rename("HYG"), lqd_df["Close"].rename("LQD")], axis=1
        ).dropna()
        if len(joined) >= 55:
            ratio = joined["HYG"] / joined["LQD"]
            ma55 = ratio.tail(55).mean()
            widening = bool(ratio.iloc[-1] < ma55 * 0.995)
            return widening, f"HYG/LQD Ratio vs 55-DMA: {ratio.iloc[-1]:.4f} vs {ma55:.4f}"

    return False, "Keine Credit-Daten verfügbar (Neutral angenommen)"


def compute_real_yield_and_tp(
    dfii10: pd.Series, tp10: pd.Series, tnx_df: pd.DataFrame
) -> Tuple[int, bool, str]:
    """
    Berechnet:
    - 1-Monats-Veränderung der 10Y TIPS Realzinsen in Basispunkten (Buch-Schwelle: > +14 Bp)
    - Term-Premium-Schock nach Kim-Wright (Buch-Schwelle: > +10 Bp in 1 Monat)
    """
    real_yield_bps = 0
    if len(dfii10) >= 22:
        # DFII10 ist in Prozent (z. B. 2.15) -> *100 für Basispunkte
        diff_pct = float(dfii10.iloc[-1] - dfii10.iloc[-21])
        real_yield_bps = int(round(diff_pct * 100.0))
    elif len(tnx_df) >= 22:
        # Fallback: 10Y Nominalrendite (^TNX)
        diff_pct = float(tnx_df["Close"].iloc[-1] - tnx_df["Close"].iloc[-21])
        real_yield_bps = int(round(diff_pct * 100.0))

    tp_spike = False
    tp_bps = 0
    if len(tp10) >= 22:
        tp_diff = float(tp10.iloc[-1] - tp10.iloc[-21])
        tp_bps = int(round(tp_diff * 100.0))
        tp_spike = tp_bps > 10
    else:
        # Fallback, falls Kim-Wright-Serie verzögert ist
        tp_spike = real_yield_bps > 18

    detail = f"10Y Realzins 1M: {real_yield_bps:+d} Bp | Kim-Wright TP 1M: {tp_bps:+d} Bp"
    return real_yield_bps, tp_spike, detail


def compute_bank_reserves_trend(wresbal: pd.Series) -> Tuple[str, str]:
    """
    Bewertet den 4-Wochen-Trend der Fed Bankreserven (WRESBAL, Kapitel 8.5).
    Steigende Bankreserven -> Bullish für Tech/NDX.
    """
    if len(wresbal) < 5:
        return "flat", "Fed Bankreserven: Daten nicht verfügbar"

    latest = float(wresbal.iloc[-1])
    four_w_ago = float(wresbal.iloc[-5])
    diff_bn = (latest - four_w_ago) / 1000.0  # WRESBAL ist in Millionen USD -> Mrd. USD

    if diff_bn > 15.0:
        trend = "up"
    elif diff_bn < -15.0:
        trend = "down"
    else:
        trend = "flat"

    return trend, f"Fed Bankreserven 4W: {diff_bn:+.1f} Mrd. USD ({trend})"


def compute_news_regime_and_cesi_proxy(
    qqq_df: pd.DataFrame, tnx_df: pd.DataFrame, copper_df: pd.DataFrame, gold_df: pd.DataFrame
) -> Tuple[int, str, str]:
    """
    Da Citi CESI proprietär ist, berechnen wir einen transparenten Makro-Proxy:
    1. Wachstums-Momentum (Proxy für CESI Level):
       Kombination aus 20-Tage-Momentum von Copper/Gold-Ratio (Kapitel 14.6) und 10Y-Rendite.
    2. Good-News / Bad-News-Regime (Kapitel 9.7):
       Rollierende 20-Tage-Korrelation zwischen QQQ-Tagesrenditen und 10Y-Renditeänderungen.
       - Positive Korrelation (Aktien steigen mit höheren Zinsen) = Good News is Good News / Wachstumsfokus
       - Negative Korrelation (Aktien fallen bei höheren Zinsen) = Good News is Bad News (Zins-/Inflationsangst)
    """
    cesi_proxy = 0
    corr = 0.0

    # Proxy für Wachstums-Überraschungen via Copper/Gold Ratio (Kapitel 14.6)
    if not copper_df.empty and not gold_df.empty:
        cg = pd.concat(
            [copper_df["Close"].rename("HG"), gold_df["Close"].rename("GC")], axis=1
        ).dropna()
        if len(cg) >= 25:
            ratio = cg["HG"] / cg["GC"]
            mom_20d_pct = float((ratio.iloc[-1] / ratio.iloc[-21] - 1.0) * 100.0)
            # Skalierung auf typische CESI-Spanne (-100 bis +100)
            cesi_proxy = int(max(-100, min(100, round(mom_20d_pct * 8.0))))

    # Korrelation QQQ vs 10Y-Yield-Änderung
    if not qqq_df.empty and not tnx_df.empty:
        joined = pd.concat(
            [qqq_df["Close"].rename("QQQ"), tnx_df["Close"].rename("TNX")], axis=1
        ).dropna()
        if len(joined) >= 25:
            qqq_ret = joined["QQQ"].pct_change().tail(20)
            tnx_chg = joined["TNX"].diff().tail(20)
            val = qqq_ret.corr(tnx_chg)
            if pd.notna(val):
                corr = float(val)

    # Einordnung in die 4 Buch-Regime
    if corr >= 0.05:
        regime = "good_is_good" if cesi_proxy >= -5 else "recession_fear"
    else:
        regime = "good_is_bad" if cesi_proxy >= 0 else "bad_is_good"

    detail = f"CESI-Proxy (Cu/Au): {cesi_proxy:+d} | QQQ/10Y-Korr(20d): {corr:+.2f} -> {regime}"
    return cesi_proxy, regime, detail


def compute_local_bias_preview(payload: Dict) -> Tuple[int, str]:
    """
    Spiegelt exakt die Berechnungslogik aus MacroBiasApp.jsx für Log-Ausgabe & Telegram.
    """
    ma_dist = payload["ma200DistancePct"]
    ma_score = 45 if ma_dist > 12 else (75 if ma_dist > 0 else (-45 if ma_dist > -6 else -85))

    vix = payload["vix"]
    vrp = vix - payload["realizedVol1m"]
    vrp_score = 40 if vix >= 50 else (80 if vrp >= 4 else (30 if vrp >= 0 else -35))

    credit_score = (
        -95 if (payload["hySpreadWidening"] and vix >= 22)
        else (-50 if payload["hySpreadWidening"] else 45)
    )

    ry = payload["realYieldTrendBps"]
    rates_score = -65 if ry > 12 else (-20 if ry > 0 else 55)
    if payload["termPremiumSpike"]:
        rates_score -= 40
    rates_score = max(-100, min(100, rates_score))

    reg = payload["newsRegime"]
    if reg == "good_is_good":
        reg_score = 80 if payload["cesiLevel"] >= 0 else 35
    elif reg == "bad_is_good":
        reg_score = 45
    elif reg == "good_is_bad":
        reg_score = -55
    else:
        reg_score = -85

    liq_map = {"up": 70, "flat": 10, "down": -65}
    liq_score = liq_map.get(payload["bankReservesTrend"], 10)

    ev = payload["eventDay"]
    ev_dir = payload["intradayEventDir"]
    if ev == "fomc":
        ev_score = 45 if ev_dir == "down" else 65
    elif ev == "nfp":
        ev_score = -30 if ev_dir == "down" else 35
    elif ev == "tariff":
        ev_score = -60
    else:
        ev_score = 0

    total = (
        ma_score * 0.18
        + vrp_score * 0.20
        + credit_score * 0.15
        + rates_score * 0.12
        + reg_score * 0.10
        + liq_score * 0.10
        + ev_score * 0.15
    )
    score = int(round(total))
    label = "BULLISH BIAS" if score >= 25 else ("BEARISH BIAS" if score <= -25 else "NEUTRAL / RANGE")
    return score, label


# =============================================================================
# 4. OPTIONALER TELEGRAM-PUSH (FALLS SECRETS GESETZT SIND)
# =============================================================================
def send_telegram_alert(payload: Dict, score: int, label: str) -> None:
    """
    Sendet optional eine kurze Morgen-Zusammenfassung an Telegram,
    wenn TELEGRAM_BOT_TOKEN und TELEGRAM_CHAT_ID gesetzt sind.
    """
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return

    vrp = round(payload["vix"] - payload["realizedVol1m"], 1)
    icon = "🟢" if score >= 25 else ("🔴" if score <= -25 else "🟡")
    text = (
        f"{icon} *Daily Macro Bias — NAS100 / QQQ / MNQ1*\n"
        f"Score: *{score:+d}* ({label})\n"
        f"Spot: `{payload['spotPrice']}` | 200-DMA: `{payload['ma200DistancePct']:+.1f}%`\n"
        f"VIX: `{payload['vix']}` | RV1M: `{payload['realizedVol1m']}` | VRP: `{vrp:+.1f}`\n"
        f"Realzins 1M: `{payload['realYieldTrendBps']:+d} Bp` | TP-Spike: `{payload['termPremiumSpike']}`\n"
        f"Credit Canary: `{'WARNUNG' if payload['hySpreadWidening'] else 'OK'}` | Reserven: `{payload['bankReservesTrend']}`\n"
        f"Regime: `{payload['newsRegime']}` | Event: `{payload['eventDay'].upper()}`\n"
        f"Stand: {payload['updatedAt']}"
    )

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    data = json.dumps(
        {"chat_id": chat_id, "text": text, "parse_mode": "Markdown"}
    ).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status == 200:
                print("[OK] Telegram-Benachrichtigung gesendet.")
    except Exception as exc:
        print(f"[WARNUNG] Telegram-Versand fehlgeschlagen: {exc}")


# =============================================================================
# 5. EINMALIGES GITHUB-ACTIONS SETUP
# =============================================================================
def generate_github_setup() -> None:
    """
    Erstellt automatisch .github/workflows/daily_bias.yml und requirements.txt,
    damit der Nutzer die Cloud-Automatisierung in 1 Minute aktivieren kann.
    """
    wf_dir = Path(".github") / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)
    wf_file = wf_dir / "daily_bias.yml"
    req_file = Path("requirements.txt")

    wf_file.write_text(GITHUB_WORKFLOW_YAML, encoding="utf-8")
    req_file.write_text(REQUIREMENTS_TXT, encoding="utf-8")

    print("[OK] Automatische Cloud-Dateien wurden erstellt:")
    print(f"  - {wf_file}")
    print(f"  - {req_file}")
    print(
        "\nNächste Schritte:\n"
        "  1. git add fetch_macro_bias.py requirements.txt .github/workflows/daily_bias.yml\n"
        "  2. git commit -m 'feat: add daily macro bias automation'\n"
        "  3. git push\n"
        "  4. In GitHub unter 'Actions' einmal manuell starten -> danach läuft es jeden Morgen automatisch."
    )


# =============================================================================
# 6. HAUPTPROGRAMM
# =============================================================================
def run_pipeline() -> None:
    print("[START] Rufe Live-Marktdaten & FRED-Makrodaten ab...")

    # 1) Marktdaten von Yahoo Finance
    nq_df = fetch_yf_history("NQ=F", period="1mo")
    qqq_df = fetch_yf_history("QQQ", period="1y")
    ndx_df = fetch_yf_history("^NDX", period="1y")
    vix_df = fetch_yf_history("^VIX", period="3mo")
    tnx_df = fetch_yf_history("^TNX", period="3mo")
    hyg_df = fetch_yf_history("HYG", period="6mo")
    lqd_df = fetch_yf_history("LQD", period="6mo")
    copper_df = fetch_yf_history("HG=F", period="3mo")
    gold_df = fetch_yf_history("GC=F", period="3mo")

    # 2) Makrodaten von FRED (ohne API-Key)
    dfii10 = fetch_fred_csv("DFII10")           # 10Y TIPS Real Yield
    tp10 = fetch_fred_csv("THREEFYTP10")        # Kim-Wright 10Y Term Premium
    wresbal = fetch_fred_csv("WRESBAL")         # Fed Bank Reserves
    hy_oas = fetch_fred_csv("BAMLH0A0HYM2")     # US High Yield OAS

    # 3) Referenzkurs & 200-DMA
    ref_df = ndx_df if not ndx_df.empty else qqq_df
    if not nq_df.empty:
        spot_price = round(float(nq_df["Close"].iloc[-1]), 2)
    elif not ref_df.empty:
        spot_price = round(float(ref_df["Close"].iloc[-1]), 2)
    else:
        spot_price = 0.0

    ma200_dist = compute_200dma_distance(ref_df["Close"]) if not ref_df.empty else 0.0

    # 4) VIX & 1M Realized Vol (VRP)
    vix_val = round(float(vix_df["Close"].iloc[-1]), 2) if not vix_df.empty else 16.0
    rv_1m = compute_realized_vol_1m(qqq_df["Close"] if not qqq_df.empty else ref_df["Close"])

    # 5) Credit Canary, Realzinsen, Bankreserven, News-Regime
    hy_widening, credit_note = compute_credit_canary(hy_oas, hyg_df, lqd_df)
    ry_bps, tp_spike, rates_note = compute_real_yield_and_tp(dfii10, tp10, tnx_df)
    res_trend, res_note = compute_bank_reserves_trend(wresbal)
    cesi_lvl, news_regime, regime_note = compute_news_regime_and_cesi_proxy(
        qqq_df, tnx_df, copper_df, gold_df
    )

    # 6) Event-Tag & Intraday-Richtung
    now_utc = dt.datetime.now(dt.timezone.utc)
    # Einfache CET/CEST-Anzeige (UTC+1 / UTC+2)
    tz_ch = dt.timezone(dt.timedelta(hours=1))
    now_ch = now_utc.astimezone(tz_ch)
    event_day = detect_event_day(now_ch.date())

    intraday_dir = "neutral"
    if event_day != "none" and not nq_df.empty and len(nq_df) >= 2:
        day_chg_pct = (nq_df["Close"].iloc[-1] / nq_df["Close"].iloc[-2] - 1.0) * 100.0
        if day_chg_pct > 0.5:
            intraday_dir = "up"
        elif day_chg_pct < -0.5:
            intraday_dir = "down"

    # 7) JSON-Payload im exakten Schema für MacroBiasApp.jsx
    summary_notes = " | ".join([credit_note, rates_note, res_note, regime_note])
    payload = {
        "updatedAt": now_ch.strftime("%d.%m.%Y %H:%M CET"),
        "instrument": "MNQ1 / NAS100 / QQQ",
        "spotPrice": spot_price,
        "ma200DistancePct": ma200_dist,
        "vix": vix_val,
        "realizedVol1m": rv_1m,
        "realYieldTrendBps": ry_bps,
        "termPremiumSpike": tp_spike,
        "hySpreadWidening": hy_widening,
        "bankReservesTrend": res_trend,
        "cesiLevel": cesi_lvl,
        "newsRegime": news_regime,
        "eventDay": event_day,
        "intradayEventDir": intraday_dir,
        "notes": summary_notes,
    }

    OUTPUT_JSON_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    score, label = compute_local_bias_preview(payload)
    print(f"[OK] {OUTPUT_JSON_PATH} erfolgreich geschrieben.")
    print(f"     -> Tages-Bias: {score:+d} ({label}) | Spot: {spot_price} | VIX: {vix_val} | RV1M: {rv_1m}")
    print(f"     -> Details: {summary_notes}")

    send_telegram_alert(payload, score, label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Vollautomatischer Tages-Bias Fetcher für NAS100 / QQQ / MNQ1"
    )
    parser.add_argument(
        "--setup-github",
        action="store_true",
        help="Erstellt .github/workflows/daily_bias.yml und requirements.txt für die Cloud-Automatisierung.",
    )
    args = parser.parse_args()

    if args.setup_github:
        generate_github_setup()
    else:
        run_pipeline()
