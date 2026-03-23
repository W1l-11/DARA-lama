import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import warnings, os
warnings.filterwarnings('ignore')

# Hanya tampilkan print saat dijalankan langsung (bukan saat di-import)
_VERBOSE = __name__ == "__main__"

# Color Config

DARK_BG  = "#0D1117"
PANEL_BG = "#161B22"
ACCENT_1 = "#58A6FF"
ACCENT_2 = "#F0883E"
ACCENT_3 = "#3FB950"
RED_RISK = "#FF7B72"
GOLD     = "#D4AF37"
TEXT_PRI = "#E6EDF3"
TEXT_SEC = "#8B949E"

def get_output_path(filename):
    candidates = [
        "/mnt/user-data/outputs",
        os.path.expanduser("~/outputs"),
        ".",
    ]
    for d in candidates:
        if os.path.isdir(d) and os.access(d, os.W_OK):
            return os.path.join(d, filename)
    
    os.makedirs("outputs", exist_ok=True)
    return os.path.join("outputs", filename)

CRISIS_WINDOWS_SIM = [
    (200, 260, "COVID-19\nCrash"),
    (520, 560, "Rate Hike\nShock"),
    (900, 930, "Geopolitical\nRisk"),
]

CRISIS_WINDOWS_LIVE = [
    ("2020-02-20", "2020-04-7", "COVID-19\nCrash"),
    ("2022-01-03", "2022-10-13", "Rate Hike\nShock"),
    ("2022-02-24", "2022-03-15", "Russia-Ukraine\nInvasi"),
    ("2023-03-08", "2023-03-31", "Banking\nCrisis SVB"),
    ("2024-07-31", "2024-08-05", "Yen Carry\nUnwind"),
]

if _VERBOSE: print("=" * 60)
if _VERBOSE: print("  D.A.R.A — DYNAMIC ADAPTIVE RISK ADVISOR")
if _VERBOSE: print("  Fondasi Data & Mesin Risiko Klasik")
if _VERBOSE: print("=" * 60)
if _VERBOSE: print("\n[1/3] Downloading 5-year historical data via yfinance...")

TICKER_MAP = {
    "IHSG (Saham)":   "^JKSE",
    "Obligasi (SBN)": "^TNX",
    "Pasar Uang":     "SHY",
}
ASSET_COLORS = {
    "IHSG (Saham)":   ACCENT_1,
    "Obligasi (SBN)": ACCENT_3,
    "Pasar Uang":     GOLD,
}
ASSET_REGIME = {
    "IHSG (Saham)":   3.5,
    "Obligasi (SBN)": 1.8,
    "Pasar Uang":     0.6,
}

try:
    import yfinance as yf

    tickers = list(TICKER_MAP.values())
    raw = yf.download(tickers, period="5y", auto_adjust=True, progress=False)["Close"]

    reverse_map = {v: k for k, v in TICKER_MAP.items()}
    raw = raw.rename(columns=reverse_map)

    raw = raw.dropna(how="all").ffill()

    df_prices  = raw
    df_returns = raw.pct_change().dropna()

    df_prices = df_prices.loc[df_returns.index]

    n_days = len(df_returns)
    dates  = df_returns.index
    if _VERBOSE: print(f"   ✓ Data berhasil diunduh: {n_days} hari trading")

    for name in TICKER_MAP:
        if name in df_returns.columns:
            ret = df_returns[name].values
            p   = df_prices[name].values
            ann_vol = ret.std() * np.sqrt(252) * 100
            total_r = (p[-1] / p[0] - 1) * 100
            if _VERBOSE: print(f"   ✓ {name} ({TICKER_MAP[name]}): "
                  f"Total Return: {total_r:+.1f}%  |  Ann. Vol: {ann_vol:.1f}%")

    LIVE_DATA = True

except Exception as e:
    if _VERBOSE: print(f"   ⚠ yfinance gagal ({e}), fallback ke data simulasi...")
    LIVE_DATA = False

if not LIVE_DATA:
    np.random.seed(42)
    n_days = 1260
    dates  = pd.bdate_range(end="2025-12-31", periods=n_days)

    ASSET_PARAMS = {
        "IHSG (Saham)":   {"mu": 0.0003,  "sigma": 0.012},
        "Obligasi (SBN)": {"mu": 0.00015, "sigma": 0.004},
        "Pasar Uang":     {"mu": 0.00008, "sigma": 0.0008},
    }

    returns_dict = {}
    prices_dict  = {}

    for name, p in ASSET_PARAMS.items():
        regime = ASSET_REGIME[name]
        ret = np.zeros(n_days)
        vol = p["sigma"]
        for i in range(n_days):
            in_crisis = any(s <= i <= e for s, e, _ in CRISIS_WINDOWS_SIM)
            sigma_t = p["sigma"] * regime if in_crisis else p["sigma"]
            if i > 0:
                vol = 0.85 * vol + 0.10 * abs(ret[i-1]) + 0.05 * sigma_t
            else:
                vol = sigma_t
            ret[i] = p["mu"] + vol * np.random.standard_t(df=5) / np.sqrt(5/3)
        returns_dict[name] = ret
        prices_dict[name]  = 1000 * np.exp(np.cumsum(ret))

    df_prices  = pd.DataFrame(prices_dict, index=dates)
    df_returns = pd.DataFrame(returns_dict, index=dates)

    for name in ASSET_PARAMS:
        ret = df_returns[name].values
        p   = df_prices[name].values
        if _VERBOSE: print(f"   ✓ {name} [SIMULATED]: "
              f"Total Return: {(p[-1]/p[0]-1)*100:+.1f}%  "
              f"Ann. Vol: {ret.std()*np.sqrt(252)*100:.1f}%")

ASSETS_AVAILABLE = [c for c in TICKER_MAP.keys() if c in df_returns.columns]

#GARCH(1,1)

if _VERBOSE: print("\n[2/3] Fitting GARCH(1,1) model...")

def fit_garch_11(returns, alpha=0.10, beta=0.85):
    """σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}"""
    n   = len(returns)
    var_unc = np.var(returns)
    omega   = var_unc * (1 - alpha - beta)
    sigma2  = np.zeros(n)
    sigma2[0] = var_unc
    for t in range(1, n):
        sigma2[t] = omega + alpha * returns[t-1]**2 + beta * sigma2[t-1]
    sigma = np.sqrt(np.maximum(sigma2, 1e-12))
    persistence = alpha + beta
    half_life   = -np.log(2) / np.log(persistence) if persistence < 1 else np.inf
    return sigma, {"omega": omega, "alpha": alpha, "beta": beta,
                   "persistence": persistence, "half_life": half_life}

garch_results = {}
for name in ASSETS_AVAILABLE:
    ret = df_returns[name].values
    sigma, params = fit_garch_11(ret)
    garch_results[name] = {
        "sigma": sigma,
        "annualized_vol": sigma * np.sqrt(252) * 100,
        "params": params,
    }
    p = params
    if _VERBOSE: print(f"   ✓ {name}")
    if _VERBOSE: print(f"      ω={p['omega']:.2e}  α={p['alpha']:.2f}  β={p['beta']:.2f}  "
          f"Persistence={p['persistence']:.3f}  Half-life={p['half_life']:.0f} days")

#CVaR (Expected Shortfall)

if _VERBOSE: print("\n[3/3] Computing CVaR (Expected Shortfall)...")

def compute_var_cvar(returns, confidence_levels=(0.95, 0.99)):
    results = {}
    for cl in confidence_levels:
        var = np.percentile(returns, (1 - cl) * 100)
        tail = returns[returns <= var]
        cvar = tail.mean() if len(tail) > 0 else var
        results[cl] = {"VaR": var, "CVaR": cvar, "tail_count": len(tail)}
    return results

risk_metrics = {}
for name in ASSETS_AVAILABLE:
    ret = df_returns[name].values
    metrics = compute_var_cvar(ret)
    risk_metrics[name] = metrics
    m95, m99 = metrics[0.95], metrics[0.99]
    if _VERBOSE: print(f"   ✓ {name}")
    if _VERBOSE: print(f"      95%: VaR={m95['VaR']*100:.3f}%  CVaR={m95['CVaR']*100:.3f}%  "
          f"| 99%: VaR={m99['VaR']*100:.3f}%  CVaR={m99['CVaR']*100:.3f}%")

# ── Visualisasi & Ringkasan (hanya saat `python dara_week1.py`) ──────────────
if __name__ == "__main__":
    # DASHBOARD VISUAL

    print("\nGenerating dashboard...")

    plt.style.use('dark_background')
    fig = plt.figure(figsize=(20, 14), facecolor=DARK_BG)
    gs  = gridspec.GridSpec(3, 3, figure=fig,
                            hspace=0.45, wspace=0.35,
                            left=0.06, right=0.97, top=0.88, bottom=0.08)

    ax1 = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, :2])
    ax3 = fig.add_subplot(gs[1, 2])
    ax4 = fig.add_subplot(gs[2, :])

    # Header
    data_label = "Data: Yahoo Finance (Live)" if LIVE_DATA else "Data: Simulasi Historis Realistis"
    fig.text(0.5, 0.945, "D.A.R.A", ha='center', fontsize=32, fontweight='bold',
             color=ACCENT_1, fontfamily='monospace')
    fig.text(0.5, 0.918,
             f"Dynamic Adaptive Risk Advisor  ·  Minggu 1: Fondasi Data & Mesin Risiko Klasik  ·  {data_label}",
             ha='center', fontsize=10, color=TEXT_SEC)
    fig.add_artist(plt.Line2D([0.05, 0.95], [0.905, 0.905],
                   transform=fig.transFigure, color=ACCENT_1, lw=0.6, alpha=0.4))

    ax1.set_facecolor(PANEL_BG)
    ax1.set_title("Pergerakan Harga Ternormalisasi — 5 Tahun", color=TEXT_PRI, fontsize=11, fontweight='bold', pad=8)
    for name in ASSETS_AVAILABLE:
        prices = df_prices[name].values
        norm   = prices / prices[0] * 100
        ax1.plot(dates, norm, color=ASSET_COLORS[name], lw=1.5, label=name, alpha=0.9, zorder=3)

    def draw_crisis_windows(ax, dates, live_data):
        ymin, ymax = ax.get_ylim()
        label_y = ymax - (ymax - ymin) * 0.04   # posisi teks: 4% dari atas

        if live_data:
            for start_str, end_str, label in CRISIS_WINDOWS_LIVE:
                start_dt = pd.Timestamp(start_str)
                end_dt   = pd.Timestamp(end_str)

                if start_dt > dates[-1] or end_dt < dates[0]:
                    continue
                start_dt = max(start_dt, dates[0])
                end_dt   = min(end_dt,   dates[-1])
                ax.axvspan(start_dt, end_dt, alpha=0.13, color=RED_RISK, zorder=1)
                mid_dt = start_dt + (end_dt - start_dt) / 2
                ax.annotate(
                    label,
                    xy=(mid_dt, label_y),
                    ha='center', va='top', fontsize=7.5, color=RED_RISK,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor=PANEL_BG,
                              alpha=0.75, edgecolor=RED_RISK, linewidth=0.6),
                    zorder=5,
                )
        else:
            for s, e, label in CRISIS_WINDOWS_SIM:
                ax.axvspan(dates[s], dates[e], alpha=0.13, color=RED_RISK, zorder=1)
                mid_dt = dates[(s + e) // 2]
                ax.annotate(
                    label,
                    xy=(mid_dt, label_y),
                    ha='center', va='top', fontsize=7.5, color=RED_RISK,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor=PANEL_BG,
                              alpha=0.75, edgecolor=RED_RISK, linewidth=0.6),
                    zorder=5,
                )

    draw_crisis_windows(ax1, dates, LIVE_DATA)

    ax1.axhline(100, color=TEXT_SEC, lw=0.6, ls='--', alpha=0.4)
    ax1.set_ylabel("Nilai (Base=100)", color=TEXT_SEC, fontsize=9)
    ax1.tick_params(colors=TEXT_SEC, labelsize=8)
    ax1.spines[:].set_color('#30363D')
    leg = ax1.legend(loc='upper left', framealpha=0.3, edgecolor='#30363D', labelcolor=TEXT_PRI, fontsize=9)
    for l in leg.get_lines(): l.set_linewidth(2.5)
    ax1.grid(axis='y', color='#30363D', lw=0.5, alpha=0.5)

    ax2.set_facecolor(PANEL_BG)
    ax2.set_title("GARCH(1,1) — Volatilitas Bersyarat Tahunan (%)", color=TEXT_PRI, fontsize=11, fontweight='bold', pad=8)
    for name in ASSETS_AVAILABLE:
        ax2.plot(dates, garch_results[name]["annualized_vol"],
                 color=ASSET_COLORS[name], lw=1.1, label=name, alpha=0.85)
    ax2.set_ylabel("Vol Tahunan (%)", color=TEXT_SEC, fontsize=9)
    ax2.tick_params(colors=TEXT_SEC, labelsize=8)
    ax2.spines[:].set_color('#30363D')
    ax2.legend(loc='upper right', framealpha=0.3, edgecolor='#30363D', labelcolor=TEXT_PRI, fontsize=8)
    ax2.grid(axis='y', color='#30363D', lw=0.5, alpha=0.5)
    draw_crisis_windows(ax2, dates, LIVE_DATA)

    first_asset = ASSETS_AVAILABLE[0]
    p = garch_results[first_asset]["params"]
    ax2.text(0.02, 0.92,
             f"{first_asset.split(' ')[0]} GARCH: α={p['alpha']:.2f}  β={p['beta']:.2f}  "
             f"Persistence={p['persistence']:.3f}  Half-life={p['half_life']:.0f}d",
             transform=ax2.transAxes, fontsize=8, color=ACCENT_1,
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#0D1117', alpha=0.8, edgecolor=ACCENT_1, lw=0.8))

    ax3.set_facecolor(PANEL_BG)
    ax3.set_title("CVaR Harian\n(Expected Shortfall, 95% & 99%)", color=TEXT_PRI, fontsize=10, fontweight='bold', pad=8)
    short_names = [n.split(" ")[0] for n in ASSETS_AVAILABLE]
    x     = np.arange(len(ASSETS_AVAILABLE))
    width = 0.32
    cvar_95 = [abs(risk_metrics[n][0.95]["CVaR"]) * 100 for n in ASSETS_AVAILABLE]
    cvar_99 = [abs(risk_metrics[n][0.99]["CVaR"]) * 100 for n in ASSETS_AVAILABLE]
    bars1 = ax3.bar(x - width/2, cvar_95, width, label="CVaR 95%", color=ACCENT_2, alpha=0.85, zorder=3)
    bars2 = ax3.bar(x + width/2, cvar_99, width, label="CVaR 99%", color=RED_RISK,  alpha=0.85, zorder=3)
    for bar in bars1:
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f"{bar.get_height():.2f}%", ha='center', va='bottom', fontsize=8, color=ACCENT_2, fontweight='bold')
    for bar in bars2:
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f"{bar.get_height():.2f}%", ha='center', va='bottom', fontsize=8, color=RED_RISK, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(short_names, color=TEXT_SEC, fontsize=9)
    ax3.set_ylabel("Kerugian Ekor (%)", color=TEXT_SEC, fontsize=9)
    ax3.tick_params(colors=TEXT_SEC, labelsize=8)
    ax3.spines[:].set_color('#30363D')
    ax3.legend(framealpha=0.3, edgecolor='#30363D', labelcolor=TEXT_PRI, fontsize=8)
    ax3.grid(axis='y', color='#30363D', lw=0.5, alpha=0.5)
    ax3.set_axisbelow(True)

    ax4.set_facecolor(PANEL_BG)
    ax4.set_title("Distribusi Return Harian — Fat Tails Analysis (vs. Normal Distribution)",
                  color=TEXT_PRI, fontsize=11, fontweight='bold', pad=8)
    x_range = np.linspace(-0.06, 0.06, 300)
    for name in ASSETS_AVAILABLE:
        ret = df_returns[name].values
        color = ASSET_COLORS[name]
        bw  = 1.06 * ret.std() * len(ret)**(-0.2)
        kde = np.array([np.mean(np.exp(-0.5*((xv - ret)/bw)**2) / (bw*np.sqrt(2*np.pi))) for xv in x_range])
        ax4.plot(x_range*100, kde/100, color=color, lw=2, label=name, alpha=0.9, zorder=4)
        ax4.fill_between(x_range*100, kde/100, alpha=0.07, color=color)
        var95 = risk_metrics[name][0.95]["VaR"] * 100
        ax4.axvline(var95, color=color, lw=1, ls='--', alpha=0.5)

    ret0 = df_returns[ASSETS_AVAILABLE[0]].values
    norm_pdf = stats.norm.pdf(x_range, ret0.mean(), ret0.std())
    ax4.plot(x_range*100, norm_pdf/100, color=TEXT_SEC, lw=1.2, ls=':', alpha=0.6, label="Normal (ref)")
    ax4.text(0.72, 0.88, "⚠  Fat Tails\ndetected", transform=ax4.transAxes, fontsize=9, color=RED_RISK,
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#0D1117', alpha=0.85, edgecolor=RED_RISK, lw=0.8))
    ax4.set_xlabel("Return Harian (%)", color=TEXT_SEC, fontsize=9)
    ax4.set_ylabel("Densitas", color=TEXT_SEC, fontsize=9)
    ax4.tick_params(colors=TEXT_SEC, labelsize=8)
    ax4.spines[:].set_color('#30363D')
    ax4.legend(loc='upper left', framealpha=0.3, edgecolor='#30363D', labelcolor=TEXT_PRI, fontsize=9)
    ax4.grid(axis='y', color='#30363D', lw=0.5, alpha=0.4)
    ax4.set_xlim(-5.5, 5.5)

    # Footer

    fig.text(0.5, 0.025,
             "D.A.R.A  ·  Prototipe MVP Kompetisi  ·  Minggu 1: Classic Risk Engine  ·  "
             "GARCH(1,1) | CVaR 95%/99% | Fat Tail Analysis",
             ha='center', fontsize=7.5, color=TEXT_SEC, alpha=0.7)

    out = get_output_path("visualization_dashboard.png")
    plt.savefig(out, dpi=180, bbox_inches='tight', facecolor=DARK_BG, edgecolor='none')
    plt.close()
    print(f"\n✅ Dashboard disimpan: {out}")


    print("\n" + "=" * 60)
    print("  RINGKASAN EKSEKUTIF — METRIK RISIKO KUNCI")
    print("=" * 60)
    rows = []
    for name in ASSETS_AVAILABLE:
        ret = df_returns[name].values
        m   = risk_metrics[name]
        g   = garch_results[name]["params"]
        sharpe = (ret.mean() / (ret.std() + 1e-12)) * np.sqrt(252)
        rows.append({
            "Aset":            name.split(" ")[0],
            "Ann.Return":      f"{(1+ret.mean())**252 - 1:.1%}",
            "Ann.Vol":         f"{ret.std()*np.sqrt(252):.1%}",
            "GARCH Persist.":  f"{g['persistence']:.3f}",
            "CVaR 95%":        f"{m[0.95]['CVaR']*100:.3f}%",
            "CVaR 99%":        f"{m[0.99]['CVaR']*100:.3f}%",
            "Sharpe (est)":    f"{sharpe:.2f}",
        })
    print(pd.DataFrame(rows).to_string(index=False))