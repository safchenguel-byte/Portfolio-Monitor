"""
portfolio_monitor.py
Outil de suivi quotidien de portefeuille : performance, risque, contrôle de limites,
et génération automatique d'un reporting Excel + d'une factsheet PDF.

Usage :
    python portfolio_monitor.py --demo          # données simulées (marche sans internet)
    python portfolio_monitor.py                 # données réelles via yfinance
    python portfolio_monitor.py --years 2 --rf 0.03
"""
import argparse
import datetime as dt
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

# ----------------------------------------------------------------------------
# 1. PARAMÈTRES (à modifier librement)
# ----------------------------------------------------------------------------
PORTFOLIO = {            # ticker : poids
    "SPY": 0.25,         # actions US
    "EFA": 0.15,         # actions développés hors US
    "EEM": 0.10,         # actions émergents
    "AGG": 0.20,         # obligations agrégées
    "LQD": 0.10,         # obligations corporate IG
    "IEF": 0.05,         # Treasuries 7-10 ans
    "GLD": 0.10,         # or
    "VNQ": 0.05,         # immobilier coté
}
BENCHMARK = {"ACWI": 0.60, "AGG": 0.40}   # benchmark composite 60/40
FUND_NAME = "Fonds Démo Multi-Actifs"

LIMITS = {               # limites type « Risk Management / Contrôle Permanent »
    "max_weight": 0.25,          # poids max par ligne
    "var95_1d": 0.020,           # VaR 95 % 1 jour max (2 %)
    "max_drawdown": -0.10,       # alerte si drawdown < -10 %
    "tracking_error": 0.06,      # TE annualisée max
    "vol": 0.12,                 # volatilité annualisée max
}
TRADING_DAYS = 252


# ----------------------------------------------------------------------------
# 2. DONNÉES
# ----------------------------------------------------------------------------
def load_prices_live(tickers, years):
    import yfinance as yf
    end = dt.date.today()
    start = end - dt.timedelta(days=int(365 * years))
    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    return data.dropna(how="all").ffill().dropna()


def load_prices_demo(tickers, years, seed=42):
    """Prix simulés (mouvement brownien géométrique corrélé)."""
    rng = np.random.default_rng(seed)
    n = int(TRADING_DAYS * years)
    k = len(tickers)
    vols = rng.uniform(0.05, 0.22, k)
    mus = rng.uniform(0.02, 0.09, k)
    A = rng.uniform(0.2, 0.8, (k, k))
    corr = (A @ A.T)
    d = np.sqrt(np.diag(corr))
    corr = corr / np.outer(d, d)
    cov = corr * np.outer(vols, vols) / TRADING_DAYS
    rets = rng.multivariate_normal(mus / TRADING_DAYS, cov, size=n)
    idx = pd.bdate_range(end=dt.date.today(), periods=n)
    return pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=idx, columns=tickers)


# ----------------------------------------------------------------------------
# 3. CALCULS
# ----------------------------------------------------------------------------
def weighted_returns(returns, weights):
    w = pd.Series(weights)
    return returns[w.index].mul(w, axis=1).sum(axis=1)   # rebalancement quotidien


def max_drawdown(cum):
    return (cum / cum.cummax() - 1)


def compute_metrics(r_p, r_b, rf):
    cum_p, cum_b = (1 + r_p).cumprod(), (1 + r_b).cumprod()
    years = len(r_p) / TRADING_DAYS
    ann_ret = cum_p.iloc[-1] ** (1 / years) - 1
    ann_vol = r_p.std() * np.sqrt(TRADING_DAYS)
    active = r_p - r_b
    te = active.std() * np.sqrt(TRADING_DAYS)
    beta = np.cov(r_p, r_b)[0, 1] / r_b.var()
    dd = max_drawdown(cum_p)
    return {
        "Performance cumulée": cum_p.iloc[-1] - 1,
        "Performance benchmark": cum_b.iloc[-1] - 1,
        "Performance annualisée": ann_ret,
        "Volatilité annualisée": ann_vol,
        "Ratio de Sharpe": (ann_ret - rf) / ann_vol,
        "Max drawdown": dd.min(),
        "Drawdown actuel": dd.iloc[-1],
        "VaR 95% 1j (historique)": -np.percentile(r_p, 5),
        "CVaR 95% 1j": -r_p[r_p <= np.percentile(r_p, 5)].mean(),
        "Tracking error": te,
        "Information ratio": (active.mean() * TRADING_DAYS) / te if te > 0 else np.nan,
        "Bêta vs benchmark": beta,
        "Perf. dernier jour": r_p.iloc[-1],
        "Perf. 1 mois (21j)": (1 + r_p.tail(21)).prod() - 1,
    }, cum_p, cum_b, dd


def check_limits(m, weights):
    alerts = []
    for t, w in weights.items():
        if w > LIMITS["max_weight"]:
            alerts.append(("Poids", f"{t} : {w:.1%} > {LIMITS['max_weight']:.0%}"))
    if m["VaR 95% 1j (historique)"] > LIMITS["var95_1d"]:
        alerts.append(("VaR", f"{m['VaR 95% 1j (historique)']:.2%} > {LIMITS['var95_1d']:.1%}"))
    if m["Drawdown actuel"] < LIMITS["max_drawdown"]:
        alerts.append(("Drawdown", f"{m['Drawdown actuel']:.2%} < {LIMITS['max_drawdown']:.0%}"))
    if m["Tracking error"] > LIMITS["tracking_error"]:
        alerts.append(("Tracking error", f"{m['Tracking error']:.2%} > {LIMITS['tracking_error']:.0%}"))
    if m["Volatilité annualisée"] > LIMITS["vol"]:
        alerts.append(("Volatilité", f"{m['Volatilité annualisée']:.2%} > {LIMITS['vol']:.0%}"))
    return alerts


# ----------------------------------------------------------------------------
# 4. SORTIES : graphiques, Excel, PDF
# ----------------------------------------------------------------------------
def make_charts(cum_p, cum_b, dd, outdir):
    p1 = os.path.join(outdir, "perf.png")
    fig, ax = plt.subplots(figsize=(7, 3))
    (cum_p * 100).plot(ax=ax, label="Portefeuille", color="#1f3a5f", lw=1.6)
    (cum_b * 100).plot(ax=ax, label="Benchmark", color="#c0392b", lw=1.2, ls="--")
    ax.set_title("Performance (base 100)", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=.3); ax.set_xlabel("")
    fig.tight_layout(); fig.savefig(p1, dpi=160); plt.close(fig)

    p2 = os.path.join(outdir, "drawdown.png")
    fig, ax = plt.subplots(figsize=(7, 2.2))
    ax.fill_between(dd.index, dd * 100, 0, color="#c0392b", alpha=.5)
    ax.set_title("Drawdown (%)", fontsize=10); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(p2, dpi=160); plt.close(fig)
    return p1, p2


def export_excel(path, metrics, weights, returns_df, alerts):
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame({"Poids": pd.Series(weights)}).rename_axis("Ticker").to_excel(xw, sheet_name="Positions")
        pd.DataFrame({"Valeur": pd.Series(metrics)}).rename_axis("Indicateur").to_excel(xw, sheet_name="Indicateurs")
        returns_df.to_excel(xw, sheet_name="Rendements")
        pd.DataFrame(alerts or [("OK", "Aucune limite dépassée")], columns=["Type", "Détail"]).to_excel(
            xw, sheet_name="Alertes", index=False)


def fmt(k, v):
    if k in ("Ratio de Sharpe", "Information ratio", "Bêta vs benchmark"):
        return f"{v:.2f}"
    return f"{v:.2%}"


def export_pdf(path, metrics, weights, alerts, charts, demo):
    st = getSampleStyleSheet()
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=1.5*cm, rightMargin=1.5*cm,
                            topMargin=1.2*cm, bottomMargin=1.2*cm)
    s = [Paragraph(f"<b>{FUND_NAME}</b> — Factsheet", st["Title"]),
         Paragraph(f"Au {dt.date.today():%d/%m/%Y}"
                   + (" — <i>données simulées (démo)</i>" if demo else ""), st["Normal"]),
         Spacer(1, 8), Image(charts[0], width=13*cm, height=5.1*cm),
         Image(charts[1], width=13*cm, height=3.7*cm), Spacer(1, 6)]

    keys = list(metrics)
    half = (len(keys) + 1) // 2
    rows = [[keys[i], fmt(keys[i], metrics[keys[i]]),
             keys[i+half] if i+half < len(keys) else "",
             fmt(keys[i+half], metrics[keys[i+half]]) if i+half < len(keys) else ""] for i in range(half)]
    t = Table(rows, colWidths=[5*cm, 3*cm, 5*cm, 3*cm])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), .3, colors.grey),
                           ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
                           ("BACKGROUND", (2, 0), (2, -1), colors.whitesmoke)]))
    s += [Paragraph("<b>Indicateurs clés</b>", st["Heading3"]), t, Spacer(1, 6)]

    pos = [["Ticker", "Poids"]] + [[k, f"{v:.1%}"] for k, v in weights.items()]
    tp = Table(pos, colWidths=[3*cm, 3*cm])
    tp.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), .3, colors.grey),
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5f")),
                            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]))
    s += [Paragraph("<b>Positions</b>", st["Heading3"]), tp, Spacer(1, 6),
          Paragraph("<b>Contrôle des limites</b>", st["Heading3"])]
    if alerts:
        for a, d in alerts:
            s.append(Paragraph(f"<font color='red'>ALERTE {a}</font> : {d}", st["Normal"]))
    else:
        s.append(Paragraph("<font color='green'>Toutes les limites sont respectées.</font>", st["Normal"]))
    s += [Spacer(1, 8), Paragraph("<font size=6>Document généré automatiquement à titre pédagogique. "
                                  "Les performances passées ne préjugent pas des performances futures.</font>",
                                  st["Normal"])]
    doc.build(s)


# ----------------------------------------------------------------------------
# 5. MAIN
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="données simulées (sans internet)")
    ap.add_argument("--years", type=float, default=2.0)
    ap.add_argument("--rf", type=float, default=0.03, help="taux sans risque annuel")
    ap.add_argument("--out", default="output")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    tickers = sorted(set(PORTFOLIO) | set(BENCHMARK))
    prices = (load_prices_demo if a.demo else load_prices_live)(tickers, a.years)
    returns = prices.pct_change().dropna()

    r_p, r_b = weighted_returns(returns, PORTFOLIO), weighted_returns(returns, BENCHMARK)
    metrics, cum_p, cum_b, dd = compute_metrics(r_p, r_b, a.rf)
    alerts = check_limits(metrics, PORTFOLIO)

    charts = make_charts(cum_p, cum_b, dd, a.out)
    ret_df = pd.DataFrame({"Portefeuille": r_p, "Benchmark": r_b})
    export_excel(os.path.join(a.out, "reporting.xlsx"), metrics, PORTFOLIO, ret_df, alerts)
    export_pdf(os.path.join(a.out, "factsheet.pdf"), metrics, PORTFOLIO, alerts, charts, a.demo)

    print(f"\n=== {FUND_NAME} ===")
    for k, v in metrics.items():
        print(f"{k:28s} {fmt(k, v)}")
    print("\nAlertes :", alerts if alerts else "aucune")
    print(f"\nFichiers générés dans ./{a.out}/ (factsheet.pdf, reporting.xlsx)")


if __name__ == "__main__":
    main()
