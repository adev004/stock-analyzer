# ============================================================
#  STOCK ANALYZER — Streamlit Web App
#  Upload this + requirements.txt to GitHub, then deploy
#  for free at share.streamlit.io
# ============================================================

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Stock Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar settings ──────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Model Settings")
    st.caption("These control how the valuation models work. Defaults are reasonable starting points.")

    DISCOUNT_RATE = st.slider(
        "Required Annual Return (%)", 5, 20, 10, 1,
        help="Minimum yearly return you'd need to justify the risk. 10% ≈ long-run S&P 500 average."
    ) / 100

    TERMINAL_GROWTH_RATE = st.slider(
        "Long-run Growth Rate After Year 5 (%)", 1, 5, 3, 1,
        help="How fast the company grows forever after year 5. Should always be low — 3–4% ≈ GDP + inflation."
    ) / 100

    PROJECTION_YEARS = st.slider(
        "Projection Years", 3, 10, 5, 1,
        help="How many years to project in detail before applying the terminal value."
    )

    MARGIN_OF_SAFETY = st.slider(
        "Margin of Safety (%)", 5, 30, 15, 5,
        help="How far below fair value before calling a stock attractive. Higher = more conservative."
    ) / 100

    st.divider()
    st.caption("💡 Try the same stock with different settings to see how sensitive the result is.")


# ============================================================
#  HELPER FUNCTIONS
# ============================================================

def calculate_cagr(values):
    """Compound Annual Growth Rate — filters negatives, compares start to end."""
    positives = [v for v in values if v is not None and v > 0]
    if len(positives) < 2:
        return None
    years = len(positives) - 1
    return (positives[-1] / positives[0]) ** (1 / years) - 1


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_all_data(ticker):
    """Fetches all Yahoo Finance data for a ticker. Cached 1 hour to keep the app fast."""
    try:
        stock = yf.Ticker(ticker)
        info  = stock.info
        # Non-US stocks (e.g. BMW.DE) sometimes store price under different field names.
        # We try all known variants before concluding there is no price data.
        price_fields = ["currentPrice", "regularMarketPrice", "ask",
                        "bid", "previousClose", "open", "dayLow"]
        has_price = any(info.get(f) and float(info.get(f) or 0) > 0 for f in price_fields)
        if not info or not has_price:
            return None
        return {
            "info":          info,
            "financials":    stock.financials,
            "cashflow":      stock.cashflow,
            "balance_sheet": stock.balance_sheet,
            "history":       stock.history(period="5y"),
        }
    except Exception:
        return None


def get_revenue(data):
    try:
        fin = data["financials"].T.copy()
        fin.index = pd.to_datetime(fin.index)
        fin = fin.sort_index()
        for f in ["Total Revenue", "TotalRevenue", "Revenue"]:
            if f in fin.columns:
                return fin[f].dropna()
    except Exception:
        pass
    return None


def get_fcf(data):
    try:
        cf = data["cashflow"].T.copy()
        cf.index = pd.to_datetime(cf.index)
        cf = cf.sort_index()
        ocf = capex = None
        for f in ["Operating Cash Flow", "Total Cash From Operating Activities",
                  "Cash Flow From Continuing Operating Activities"]:
            if f in cf.columns:
                ocf = cf[f].dropna()
                break
        for f in ["Capital Expenditure", "Capital Expenditures",
                  "Purchase Of Property Plant And Equipment"]:
            if f in cf.columns:
                capex = cf[f].dropna()
                break
        if ocf is None or capex is None:
            return None
        ca = capex.reindex(ocf.index)
        fcf = ocf + ca if ca.dropna().mean() < 0 else ocf - ca
        return fcf.sort_index().dropna()
    except Exception:
        return None


def get_net_debt(data):
    try:
        bs = data["balance_sheet"].T.copy()
        bs.index = pd.to_datetime(bs.index)
        bs = bs.sort_index()
        row = bs.iloc[-1]
        debt = next((row[f] for f in ["Total Debt","Long Term Debt",
                    "Long Term Debt And Capital Lease Obligation"]
                    if f in row.index and not pd.isna(row[f])), 0) or 0
        cash = next((row[f] for f in ["Cash And Cash Equivalents",
                    "Cash Cash Equivalents And Short Term Investments","Cash"]
                    if f in row.index and not pd.isna(row[f])), 0) or 0
        return debt - cash
    except Exception:
        return 0


def get_margins(data, revenue):
    try:
        fin = data["financials"].T.copy()
        fin.index = pd.to_datetime(fin.index)
        fin = fin.sort_index()
        result = {}
        if revenue is None:
            return result
        for label, fields in [
            ("gross_margin",     ["Gross Profit","GrossProfit"]),
            ("operating_margin", ["Operating Income","EBIT"]),
            ("net_margin",       ["Net Income","Net Income Common Stockholders"]),
        ]:
            for f in fields:
                if f in fin.columns:
                    m = (fin[f].dropna().reindex(revenue.index) / revenue * 100).dropna()
                    if len(m) >= 2:
                        result[label] = m
                    break
        return result
    except Exception:
        return {}


def margin_trend(series):
    if series is None or len(series) < 3:
        return "Not enough data", 0
    x = np.arange(len(series)).reshape(-1, 1)
    slope = LinearRegression().fit(x, series.values).coef_[0]
    if slope > 0.5:   return f"✅ Expanding (+{slope:.1f}pp/yr)", slope
    elif slope < -0.5: return f"⚠️ Contracting ({slope:.1f}pp/yr)", slope
    return f"📙 Stable ({slope:+.1f}pp/yr)", slope


def run_dcf(last_fcf, growth, shares, nd, discount, label):
    if not last_fcf or last_fcf <= 0 or not shares or discount <= TERMINAL_GROWTH_RATE:
        return None
    pv, projected = 0, last_fcf
    for yr in range(1, PROJECTION_YEARS + 1):
        fade = (yr - 1) / max(PROJECTION_YEARS - 1, 1)
        projected *= (1 + growth + (TERMINAL_GROWTH_RATE - growth) * fade)
        pv += projected / ((1 + discount) ** yr)
    tv = (projected * (1 + TERMINAL_GROWTH_RATE)) / (discount - TERMINAL_GROWTH_RATE)
    pv_tv = tv / ((1 + discount) ** PROJECTION_YEARS)
    ev    = pv + pv_tv
    price = (ev - (nd or 0)) / shares
    return {"label": label, "price_per_share": price,
            "terminal_pct": pv_tv / ev * 100 if ev > 0 else None}


def verdict(current, estimated, margin=0.10):
    if not estimated or not current or estimated <= 0:
        return None, 0
    gap = (estimated - current) / current
    if gap > margin:    return "📗 Attractive", gap
    elif gap < -margin: return "📕 Expensive", gap
    return "📙 Fair", gap


# ============================================================
#  INDUSTRY PEER MAP
# ============================================================

INDUSTRY_PEER_MAP = {
    "Auto Manufacturers": [
        "TM","VOW3.DE","MBG.DE","BMW.DE","STLA","GM","F",
        "HMC","005380.KS","TSLA","RACE","TTM","NIO","LI","XPEV","RIVN","MARUTI.NS"],
    "Auto Parts": ["APTV","BWA","LEA","MGA","VC","DAN","MOD"],
    "Semiconductors": [
        "NVDA","AMD","INTC","QCOM","TSM","AVGO","MRVL",
        "MU","ON","STM","NXPI","TXN","AMAT","LRCX","ASM.AS","005930.KS"],
    "Consumer Electronics": [
        "AAPL","SSNLF","SONY","HPQ","DELL","LNVGY","066570.KS","NOK"],
    "Software—Infrastructure": [
        "MSFT","ORCL","IBM","PANW","CRWD","FTNT","ZS","CHKP","SAP","NOW"],
    "Software—Application": [
        "CRM","ADBE","NOW","WDAY","INTU","HUBS","MSFT","SAP","ORCL","DDOG","SNOW","MDB"],
    "Internet Content & Information": [
        "GOOGL","META","SNAP","PINS","BIDU","WB","TTD","MGNI"],
    "Internet Retail": [
        "AMZN","BABA","JD","SHOP","EBAY","PDD","SE","MELI","ETSY","GRAB"],
    "Banks—Diversified": [
        "JPM","BAC","WFC","C","HSBC","BCS","DB","UBS","SMFG","MFG","SAN","BBVA","IBN","HDB"],
    "Capital Markets": ["GS","MS","BLK","SCHW","RJF","UBS","DB","AMP"],
    "Drug Manufacturers—General": [
        "JNJ","PFE","MRK","LLY","ABBV","BMY","AMGN","GILD","NVO","AZN","GSK","RHHBY","SNY","BAYRY"],
    "Biotechnology": ["AMGN","GILD","REGN","VRTX","BIIB","MRNA","BNTX","INCY","ALNY"],
    "Oil & Gas Integrated": ["XOM","CVX","BP","SHEL","TTE","COP","ENB","SU","EQNR","E"],
    "Airlines": ["DAL","UAL","AAL","LUV","RYAAY","ICAGY","AFLYY","DLAKY","CPCAY","SINGF","LTM"],
    "Entertainment": ["NFLX","DIS","WBD","PARA","CMCSA","SPOT","ROKU","AMC"],
    "Luxury Goods": ["MC.PA","CFR.SW","KER.PA","RACE","BRBY.L","HESAY","CPRI","TPR","RL"],
    "Telecom Services": ["VZ","T","TMUS","VOD","ORAN","DTEGY","SK.KS","BHARTIARTL.NS"],
    "Discount Stores": ["WMT","TGT","COST","DG","DLTR","BJ","KR","TESCO.L","CARR.PA"],
    "Other Industrial Metals & Mining": ["BHP","RIO","VALE","FCX","GLNCY","NEM","GOLD","AA","NUE","MT"],
    "Aerospace & Defense": ["BA","RTX","LMT","NOC","GD","HII","AIR.PA","SAF.PA","BAESY","LDOS"],
    "REIT—Diversified": ["AMT","PLD","CCI","EQIX","O","SPG","DLR","PSA","WELL","AVB"],
    "Insurance—Diversified": ["BRK-B","AIG","MET","PRU","ALL","TRV","ALIZY","MURGY","ZURVY"],
    "Beverages—Non-Alcoholic": ["KO","PEP","MNST","KDP","CELH","STZ","CCEP"],
    "Restaurants": ["MCD","SBUX","YUM","QSR","DPZ","CMG","WEN","SHAK","CAVA","DRI"],
}

INDUSTRY_ALIASES = {
    "Automobile Manufacturers":              "Auto Manufacturers",
    "Automobiles":                           "Auto Manufacturers",
    "Auto Parts & Equipment":                "Auto Parts",
    "Semiconductors & Semiconductor Equipment": "Semiconductors",
    "Technology Hardware, Storage & Peripherals": "Consumer Electronics",
    "Computers & Peripherals":              "Consumer Electronics",
    "Software":                             "Software—Application",
    "Application Software":                 "Software—Application",
    "Systems Software":                     "Software—Infrastructure",
    "Internet & Direct Marketing Retail":   "Internet Retail",
    "Online Retail":                        "Internet Retail",
    "Interactive Media & Services":         "Internet Content & Information",
    "Banks":                               "Banks—Diversified",
    "Diversified Banks":                    "Banks—Diversified",
    "Investment Banking & Brokerage":       "Capital Markets",
    "Pharmaceuticals":                      "Drug Manufacturers—General",
    "Movies & Entertainment":               "Entertainment",
    "Wireless Telecommunication Services":  "Telecom Services",
    "Diversified Telecommunication Services": "Telecom Services",
    "Metals & Mining":                      "Other Industrial Metals & Mining",
    "Hotels, Restaurants & Leisure":        "Restaurants",
    "Insurance":                            "Insurance—Diversified",
    "Luxury":                               "Luxury Goods",
    "Personal Goods":                       "Luxury Goods",
    "Equity Real Estate Investment Trusts (REITs)": "REIT—Diversified",
}

SECTOR_FALLBACKS = {
    "Consumer Cyclical":     "Auto Manufacturers",
    "Technology":            "Semiconductors",
    "Financial Services":    "Banks—Diversified",
    "Healthcare":            "Drug Manufacturers—General",
    "Energy":                "Oil & Gas Integrated",
    "Communication Services":"Internet Content & Information",
    "Consumer Defensive":    "Beverages—Non-Alcoholic",
    "Industrials":           "Aerospace & Defense",
    "Basic Materials":       "Other Industrial Metals & Mining",
    "Real Estate":           "REIT—Diversified",
}


def get_peers(ticker, info):
    industry = (info.get("industry") or "").strip()
    sector   = (info.get("sector")   or "").strip()
    peers, matched = [], ""

    if industry in INDUSTRY_PEER_MAP:
        peers, matched = INDUSTRY_PEER_MAP[industry], industry
    elif industry in INDUSTRY_ALIASES:
        canonical = INDUSTRY_ALIASES[industry]
        peers, matched = INDUSTRY_PEER_MAP.get(canonical, []), canonical
    else:
        for key in INDUSTRY_PEER_MAP:
            kw = set(key.lower().replace("—"," ").split())
            iw = set(industry.lower().replace("—"," ").split())
            if kw & iw:
                peers, matched = INDUSTRY_PEER_MAP[key], key
                break
    if not peers:
        fb = SECTOR_FALLBACKS.get(sector, "Semiconductors")
        peers, matched = INDUSTRY_PEER_MAP.get(fb, []), fb + " (sector fallback)"

    peers = [p for p in peers if p.upper() != ticker.upper()]
    return peers[:14], matched, industry


@st.cache_data(ttl=3600, show_spinner=False)
def score_peer(peer_ticker, discount_rate, terminal_growth, projection_years):
    """Score one peer. All DCF params passed in so cache invalidates when settings change."""
    try:
        data  = fetch_all_data(peer_ticker)
        if not data:
            return None
        info  = data["info"]
        price = next((info.get(f) for f in ["currentPrice","regularMarketPrice","ask","bid","previousClose","open","dayLow"] if info.get(f) and float(info.get(f) or 0) > 0), None)
        if not price or price <= 0:
            return None

        revenue = get_revenue(data)
        fcf     = get_fcf(data)
        nd      = get_net_debt(data)
        shares  = info.get("sharesOutstanding")

        rev_cagr = calculate_cagr(revenue.sort_index().values.tolist()) \
                   if revenue is not None and len(revenue) >= 2 else None
        fcf_cagr = calculate_cagr(fcf.sort_index().values.tolist()) \
                   if fcf is not None and len(fcf) >= 2 else None

        if   fcf_cagr and 0 < fcf_cagr < 0.40: base_g = fcf_cagr
        elif rev_cagr and 0 < rev_cagr < 0.40: base_g = rev_cagr
        else:                                    base_g = 0.06

        last_fcf = fcf[fcf > 0].iloc[-1] if fcf is not None and len(fcf[fcf > 0]) else None

        score = 0
        target = info.get("targetMeanPrice")
        if target:
            up = (target - price) / price
            score += 3 if up > 0.25 else (2 if up > 0.10 else (1 if up > 0 else 0))

        dcf_r = run_dcf(last_fcf, base_g, shares, nd, discount_rate, "Base")
        if dcf_r and dcf_r["price_per_share"] > 0:
            up = (dcf_r["price_per_share"] - price) / price
            score += 3 if up > 0.25 else (2 if up > 0.05 else (1 if up > -0.10 else 0))

        if rev_cagr:
            score += 2 if rev_cagr > 0.12 else (1 if rev_cagr > 0.05 else 0)

        op_m = get_margins(data, revenue).get("operating_margin")
        if op_m is not None and len(op_m) >= 3:
            _, slope = margin_trend(op_m)
            score += 2 if slope > 0.5 else (1 if slope > 0 else 0)

        verd = ("🟢 Strong" if score >= 8 else "🟡 Moderate" if score >= 6
                else "🟠 Weak" if score >= 4 else "🔴 Avoid")

        return {
            "Ticker":    peer_ticker,
            "Company":   (info.get("shortName") or peer_ticker)[:24],
            "Price":     f"${price:,.2f}",
            "Score":     f"{score}/10",
            "_score":    score,
            "Verdict":   verd,
            "DCF Value": f"${dcf_r['price_per_share']:,.0f}" if dcf_r and dcf_r["price_per_share"] > 0 else "N/A",
            "DCF Upside":f"{(dcf_r['price_per_share']-price)/price*100:+.0f}%" if dcf_r and dcf_r["price_per_share"] > 0 else "N/A",
            "Analyst Target": f"${target:,.0f}" if target else "N/A",
            "Analyst Upside": f"{(target-price)/price*100:+.0f}%" if target else "N/A",
            "Rev CAGR":  f"{rev_cagr*100:.1f}%" if rev_cagr else "N/A",
            "Op Margin": f"{op_m.iloc[-1]:.1f}%" if op_m is not None and len(op_m) else "N/A",
            "Rec":       (info.get("recommendationKey") or "n/a").replace("_"," ").title(),
        }
    except Exception:
        return None


# ============================================================
#  CHART HELPERS
# ============================================================

def bar_chart(series, title, ylabel, color="steelblue"):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    vals   = series / 1e9
    colors = [color if v >= 0 else "tomato" for v in vals]
    ax.bar(range(len(vals)), vals, color=colors)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels([str(d.year) for d in series.index], rotation=25)
    for i, v in enumerate(vals):
        ax.text(i, v + abs(vals).max() * 0.02, f"${v:.1f}B", ha="center", fontsize=7.5)
    ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylabel)
    plt.tight_layout()
    return fig


def margin_chart(gm, om, nm, ticker, om_sig, nm_sig):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    if gm is not None and len(gm) >= 2:
        ax.plot(gm.index, gm.values, "o-", color="steelblue",  linewidth=2,
                label=f"Gross ({gm.iloc[-1]:.1f}%)")
    if om is not None and len(om) >= 2:
        ax.plot(om.index, om.values, "s-", color="seagreen",   linewidth=2,
                label=f"Operating ({om.iloc[-1]:.1f}%)")
    if nm is not None and len(nm) >= 2:
        ax.plot(nm.index, nm.values, "^-", color="darkorange", linewidth=2,
                label=f"Net ({nm.iloc[-1]:.1f}%)")
    ax.axhline(0, color="gray", linewidth=0.6, linestyle="--")
    ax.set_title(f"{ticker} — Profit Margins\nOperating: {om_sig}  |  Net: {nm_sig}", fontsize=9)
    ax.set_ylabel("Margin (%)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    return fig


def price_chart(history, ticker, w52h, w52l, a_mean):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    history["Close"].plot(ax=ax, color="darkblue", linewidth=1.5)
    if w52h: ax.axhline(w52h, color="green", linewidth=0.8, linestyle="--", label=f"52W High ${w52h:.2f}")
    if w52l: ax.axhline(w52l, color="red",   linewidth=0.8, linestyle="--", label=f"52W Low ${w52l:.2f}")
    if a_mean: ax.axhline(a_mean, color="orange", linewidth=1.1, linestyle="-.", label=f"Analyst target ${a_mean:.2f}")
    ax.set_title(f"{ticker} — 5-Year Price", fontsize=10)
    ax.set_ylabel("Price ($)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    return fig


def dcf_comparison_chart(current, dcf_list, a_mean, a_low, a_high, a_count):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    labels = ["Current"]; values = [current]; colors = ["royalblue"]
    for r in dcf_list:
        if r and r["price_per_share"] > 0:
            lbl = r["label"].split("(")[1].rstrip(")")
            labels.append(f"DCF\n{lbl}"); values.append(r["price_per_share"])
            colors.append("seagreen" if r["price_per_share"] > current else "tomato")
    if a_mean:
        n = f"\n({a_count})" if a_count else ""
        labels.append(f"Analyst{n}"); values.append(a_mean); colors.append("orange")
    if a_low:  labels.append("Analyst\nLow");  values.append(a_low);  colors.append("lightsalmon")
    if a_high: labels.append("Analyst\nHigh"); values.append(a_high); colors.append("lightgreen")

    bars = ax.bar(labels, values, color=colors, edgecolor="white")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + max(values)*0.01,
                f"${v:,.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.axhline(current, color="royalblue", linestyle="--", linewidth=1, alpha=0.6)
    ax.set_title("Price Estimates vs Current Price", fontsize=10)
    ax.set_ylabel("Price ($)")
    plt.tight_layout()
    return fig


# ============================================================
#  FULL SINGLE-STOCK ANALYSIS
# ============================================================

def show_analysis(ticker):
    data = fetch_all_data(ticker)
    if not data:
        st.error(
            f"❌ Could not load data for **{ticker}**.\n\n"
            "**Common fixes:**\n"
            "- US stocks: `AAPL` `MSFT` `TSLA`\n"
            "- German: `BMW.DE` `SAP.DE`\n"
            "- Indian: `RELIANCE.NS` `TCS.NS`\n"
            "- Japanese: `7203.T` (Toyota)\n\n"
            "Search the company on [finance.yahoo.com](https://finance.yahoo.com) "
            "for the exact symbol."
        )
        return

    info    = data["info"]
    history = data["history"]
    revenue = get_revenue(data)
    fcf     = get_fcf(data)
    nd      = get_net_debt(data)
    shares  = info.get("sharesOutstanding")
    price   = next((info.get(f) for f in ["currentPrice","regularMarketPrice",
                    "ask","bid","previousClose","open","dayLow"]
                    if info.get(f) and float(info.get(f) or 0) > 0), None)
    name    = info.get("longName") or info.get("shortName") or ticker

    if not price:
        st.error(f"No price data for **{ticker}**.")
        return

    # Growth rates
    rev_cagr = calculate_cagr(revenue.sort_index().values.tolist()) \
               if revenue is not None and len(revenue) >= 2 else None
    fcf_cagr = calculate_cagr(fcf.sort_index().values.tolist()) \
               if fcf is not None and len(fcf) >= 2 else None

    if   fcf_cagr and 0 < fcf_cagr < 0.40: base_g, g_src = fcf_cagr, f"FCF CAGR {fcf_cagr*100:.1f}%"
    elif rev_cagr and 0 < rev_cagr < 0.40: base_g, g_src = rev_cagr, f"Revenue CAGR {rev_cagr*100:.1f}%"
    else:                                    base_g, g_src = 0.06,    "Default 6%"

    last_fcf = fcf[fcf > 0].iloc[-1] if fcf is not None and len(fcf[fcf > 0]) else None

    bear = run_dcf(last_fcf, base_g*0.5,             shares, nd, DISCOUNT_RATE+0.02, "Bear (Pessimistic)")
    base = run_dcf(last_fcf, base_g,                 shares, nd, DISCOUNT_RATE,      "Base (Realistic)")
    bull = run_dcf(last_fcf, min(base_g*1.5, 0.35), shares, nd, DISCOUNT_RATE-0.01, "Bull (Optimistic)")

    a_mean  = info.get("targetMeanPrice")
    a_high  = info.get("targetHighPrice")
    a_low   = info.get("targetLowPrice")
    a_count = info.get("numberOfAnalystOpinions")
    a_rec   = (info.get("recommendationKey") or "").replace("_"," ").title()

    margins = get_margins(data, revenue)
    gm, om, nm = margins.get("gross_margin"), margins.get("operating_margin"), margins.get("net_margin")
    gm_sig, _      = margin_trend(gm)
    om_sig, om_slp = margin_trend(om)
    nm_sig, _      = margin_trend(nm)

    pe  = info.get("trailingPE")
    pss = info.get("priceToSalesTrailing12Months")
    pb  = info.get("priceToBook")
    peg = info.get("trailingPegRatio")
    w52h = info.get("fiftyTwoWeekHigh")
    w52l = info.get("fiftyTwoWeekLow")

    # Revenue trend price
    trend_price = None
    if revenue is not None and len(revenue) >= 3 and pss and shares:
        grs = revenue.pct_change().dropna() * 100
        x   = np.arange(len(grs)).reshape(-1, 1)
        pg  = np.clip(LinearRegression().fit(x, grs.values).predict([[len(grs)]])[0], -20, 35)
        trend_price = (revenue.iloc[-1] * (1 + pg/100) * pss) / shares

    # Valuation signals
    signals = []
    if base and base["price_per_share"] > 0:
        lbl, gap = verdict(price, base["price_per_share"])
        signals.append(("DCF base", lbl, base["price_per_share"], gap))
    if a_mean:
        lbl, gap = verdict(price, a_mean)
        signals.append(("Analyst consensus", lbl, a_mean, gap))
    if trend_price:
        lbl, gap = verdict(price, trend_price)
        signals.append(("Revenue trend", lbl, trend_price, gap))

    green = sum(1 for _, l, _, _ in signals if "📗" in l)
    red   = sum(1 for _, l, _, _ in signals if "📕" in l)

    # ── DISPLAY ───────────────────────────────────────────────────────────────
    st.divider()
    st.subheader(f"📊 {name} ({ticker})")

    # Key metrics
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Current Price", f"${price:,.2f}")
    c2.metric("P/E Ratio",     f"{pe:.1f}"  if pe  else "N/A", help="Price ÷ earnings. Lower = cheaper vs profits.")
    c3.metric("P/S Ratio",     f"{pss:.2f}" if pss else "N/A", help="Price ÷ sales.")
    c4.metric("PEG Ratio",     f"{peg:.2f}" if peg else "N/A", help="P/E ÷ growth. Below 1 often = undervalued.")

    c5,c6,c7,c8 = st.columns(4)
    c5.metric("52W High",  f"${w52h:,.2f}" if w52h else "N/A")
    c6.metric("52W Low",   f"${w52l:,.2f}" if w52l else "N/A")
    c7.metric("Rev CAGR",  f"{rev_cagr*100:.1f}%" if rev_cagr else "N/A",
              help="Average yearly revenue growth (compounded).")
    c8.metric("FCF CAGR",  f"{fcf_cagr*100:.1f}%" if fcf_cagr else "N/A",
              help="Average yearly free cash flow growth (compounded).")

    st.markdown("**Profit Margins (latest year)**")
    mc1,mc2,mc3 = st.columns(3)
    mc1.metric("Gross Margin",     f"{gm.iloc[-1]:.1f}%"  if gm is not None and len(gm) else "N/A", delta=gm_sig if gm is not None else None)
    mc2.metric("Operating Margin", f"{om.iloc[-1]:.1f}%"  if om is not None and len(om) else "N/A", delta=om_sig if om is not None else None)
    mc3.metric("Net Margin",       f"{nm.iloc[-1]:.1f}%"  if nm is not None and len(nm) else "N/A", delta=nm_sig if nm is not None else None)

    # Charts
    cl, cr = st.columns(2)
    with cl:
        if revenue is not None and len(revenue) >= 2:
            st.pyplot(bar_chart(revenue, f"{ticker} Annual Revenue", "Revenue ($B)"))
        if not history.empty:
            st.pyplot(price_chart(history, ticker, w52h, w52l, a_mean))
    with cr:
        if fcf is not None and len(fcf) >= 2:
            st.pyplot(bar_chart(fcf, f"{ticker} Free Cash Flow", "FCF ($B)", "seagreen"))
        if any(m is not None for m in [gm, om, nm]):
            st.pyplot(margin_chart(gm, om, nm, ticker, om_sig, nm_sig))

    # DCF
    st.markdown("---")
    st.markdown("### 🧮 DCF Valuation — 3 Scenarios")
    st.caption(f"Growth: **{base_g*100:.1f}%** ({g_src}), fading to {TERMINAL_GROWTH_RATE*100:.1f}% by year {PROJECTION_YEARS}. Discount: {DISCOUNT_RATE*100:.0f}%.")
    dc1,dc2,dc3 = st.columns(3)
    for col, res in zip([dc1,dc2,dc3], [bear,base,bull]):
        with col:
            if res and res["price_per_share"] > 0:
                lbl, gap = verdict(price, res["price_per_share"])
                st.markdown(f"**{res['label']}**")
                st.markdown(f"**${res['price_per_share']:,.2f}** ({gap*100:+.1f}%) → {lbl}")
                if res.get("terminal_pct") and res["terminal_pct"] > 70:
                    st.caption(f"⚠️ {res['terminal_pct']:.0f}% from terminal value — sensitive to assumptions.")
            else:
                st.caption("DCF unavailable — negative or missing FCF.")

    if any(r and r["price_per_share"] > 0 for r in [bear,base,bull]):
        st.pyplot(dcf_comparison_chart(price, [bear,base,bull], a_mean, a_low, a_high, a_count))

    # Analyst
    st.markdown("---")
    st.markdown("### 👩‍💼 Analyst Consensus")
    if a_mean:
        lbl, gap = verdict(price, a_mean)
        ac1,ac2,ac3 = st.columns(3)
        n = f" ({a_count} analysts)" if a_count else ""
        ac1.metric(f"Mean Target{n}", f"${a_mean:,.2f}", delta=f"{gap*100:+.1f}%")
        ac2.metric("Low Target",  f"${a_low:,.2f}"  if a_low  else "N/A")
        ac3.metric("High Target", f"${a_high:,.2f}" if a_high else "N/A")
        st.markdown(f"Consensus: **{a_rec}** → {lbl}")
    else:
        st.info("No analyst targets available for this ticker.")

    # Overall verdict
    st.markdown("---")
    st.markdown("### 🎯 Overall Verdict")

    if signals:
        for sn, sl, sp, sg in signals:
            st.markdown(f"- **{sn}:** ${sp:,.2f} ({sg*100:+.1f}%) → {sl}")
        st.markdown("")

        if green == len(signals):
            st.success("✅ **All models agree: looks attractively priced.** Current price is below all estimated fair values.")
        elif red == len(signals):
            safe = f"${base['price_per_share']*0.80:,.2f}–${base['price_per_share']*0.90:,.2f}" if base and base["price_per_share"] > 0 else "N/A"
            st.error(f"⛔ **All models agree: looks expensive.** Possible attractive entry around **{safe}** (10–20% below DCF base).")
        elif green > red:
            st.warning("🟡 **Mixed — more models lean attractive.** Worth deeper research before acting.")
        elif red > green:
            st.warning("🟡 **Mixed — more models lean expensive.** Consider waiting for a lower price.")
        else:
            st.info("⚖️ **Models are split.** No clear signal — may be fairly priced.")

        st.markdown("**Profitability health:**")
        if om_slp < -0.5:
            st.warning(f"⚠️ Operating margin contracting ({om_sig}). Costs growing faster than revenue — quality risk even if price looks cheap.")
        elif om_slp > 0.5:
            st.success(f"✅ Operating margin expanding ({om_sig}). Business becoming more efficient — adds confidence to any 'attractive' signal.")
        else:
            st.info(f"📙 Operating margin broadly stable ({om_sig}).")
    else:
        st.info("Not enough data to generate an overall verdict.")

    st.caption("⚠️ All numbers are estimates, not facts. These are educational tools — not financial advice.")


# ============================================================
#  PEER COMPARISON
# ============================================================

def show_peers(ticker):
    data = fetch_all_data(ticker)
    if not data:
        st.error(f"Could not load data for **{ticker}**. Check the ticker symbol.")
        return

    info                    = data["info"]
    peers, matched, industry = get_peers(ticker, info)

    st.divider()
    st.subheader(f"🔍 Industry Peers for {ticker}")

    if industry:
        st.markdown(
            f"**Industry detected:** `{industry}` → peer list: `{matched}`\n\n"
            "If this looks wrong, add the exchange suffix: `BMW.DE` not `BMW`."
        )
    else:
        st.warning(f"No industry returned for `{ticker}`. Using sector fallback: `{matched}`.")

    st.markdown(f"Scoring **{len(peers)} global peers** from the same industry — takes 30–60 seconds...")

    rows, bar_ui, status_ui = [], st.progress(0), st.empty()

    for i, peer in enumerate(peers):
        status_ui.text(f"Scoring {peer}... ({i+1}/{len(peers)})")
        result = score_peer(peer, DISCOUNT_RATE, TERMINAL_GROWTH_RATE, PROJECTION_YEARS)
        if result:
            rows.append(result)
        bar_ui.progress((i+1) / len(peers))

    bar_ui.empty()
    status_ui.empty()

    if not rows:
        st.error("No peer data returned. Check internet connection.")
        return

    rows.sort(key=lambda r: r["_score"], reverse=True)

    display_cols = ["Ticker","Company","Price","Score","Verdict",
                    "DCF Value","DCF Upside","Analyst Target","Analyst Upside",
                    "Rev CAGR","Op Margin","Rec"]
    df = pd.DataFrame(rows)[display_cols]

    def color_verdict(val):
        c = {"🟢":"#d4edda","🟡":"#fff3cd","🟠":"#fde8d8","🔴":"#f8d7da"}
        return f"background-color: {c.get(str(val)[0], '')}"

    st.dataframe(
        df.style.applymap(color_verdict, subset=["Verdict"]),
        use_container_width=True,
        hide_index=True,
    )

    top = [r for r in rows if r["_score"] >= 5][:3]
    if top:
        st.markdown("### 🏆 Top picks from this peer group")
        for i, r in enumerate(top, 1):
            with st.expander(f"#{i} — {r['Company']} ({r['Ticker']}) | {r['Score']} | {r['Verdict']}"):
                t1,t2,t3 = st.columns(3)
                t1.metric("Current Price",  r["Price"])
                t2.metric("DCF Value",      r["DCF Value"],
                          delta=r["DCF Upside"] if r["DCF Upside"] != "N/A" else None)
                t3.metric("Analyst Target", r["Analyst Target"],
                          delta=r["Analyst Upside"] if r["Analyst Upside"] != "N/A" else None)

    st.caption("⚠️ Peer scores are simplified snapshots — use them to narrow down which peers deserve deeper research.")


# ============================================================
#  MAIN PAGE LAYOUT
# ============================================================

st.title("📈 Stock Analyzer")
st.caption("Revenue · Free cash flow · DCF valuation · Margins · Analyst consensus · Global industry peers")

# Input row
ci, ca, cp = st.columns([3, 1, 1])
with ci:
    ticker_raw = st.text_input("Ticker", placeholder="e.g. AAPL  ·  BMW.DE  ·  RELIANCE.NS  ·  7203.T",
                                label_visibility="collapsed")
with ca:
    analyze_btn = st.button("📊 Analyze", type="primary", use_container_width=True)
with cp:
    peers_btn   = st.button("🔍 Find Peers", use_container_width=True)

ticker = ticker_raw.strip().upper()

if   analyze_btn and ticker: show_analysis(ticker)
elif peers_btn   and ticker: show_peers(ticker)
elif analyze_btn or peers_btn:
    st.warning("Enter a stock ticker first.")
else:
    st.markdown("""
**How to use:**
1. Type a stock ticker in the box above
2. Click **Analyze** for a full single-stock analysis
3. Click **Find Peers** to score and rank all competitors from the same global industry

| Country | Example tickers |
|---------|----------------|
| USA | `AAPL` `MSFT` `TSLA` `NVDA` `JPM` |
| Germany | `BMW.DE` `SAP.DE` `VOW3.DE` `SIE.DE` |
| Japan | `7203.T` (Toyota) · `7267.T` (Honda) |
| India | `RELIANCE.NS` · `TCS.NS` · `INFY.NS` |
| South Korea | `005380.KS` (Hyundai) · `005930.KS` (Samsung) |
| UK | `SHEL.L` · `BP.L` · `HSBA.L` |

Can't find a ticker? Search the company on [finance.yahoo.com](https://finance.yahoo.com) — copy the symbol exactly.

---
*For educational research only — not financial advice.*
""")
