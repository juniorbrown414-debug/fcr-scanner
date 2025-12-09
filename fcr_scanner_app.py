import datetime as dt
from dataclasses import dataclass

import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go


# ------------ CONFIG ------------
MAJOR_PAIRS = [
    ("EUR", "USD"),
    ("GBP", "USD"),
    ("USD", "JPY"),
    ("USD", "CHF"),
    ("AUD", "USD"),
    ("NZD", "USD"),
    ("USD", "CAD"),
]

DEFAULT_LOOKBACK_HOURS = 48          # how far back to scan (in hours)
FCR_SEARCH_WINDOW_MINUTES = 60       # how long after each 5m FCR bar we search on M1

# Sessions defined in *New York time* (America/New_York)
# These are the session OPEN times; the first 5m candle at these times is the "session FCR"
SESSIONS = [
    ("Asia",       dt.time(19, 0)),  # ~Tokyo open (19:00 NY)
    ("London",     dt.time(3, 0)),   # ~London open (03:00 NY)
    ("NewYork_FX", dt.time(8, 0)),   # ~NY FX open (08:00 NY)
]

# NY stock market open 09:30–09:35 candle
NY_EQUITY_OPEN_TIME = dt.time(9, 30)


# ------------ UTILS ------------

def pip_size_for_quote(quote: str) -> float:
    """Rough pip size by quote currency."""
    return 0.01 if quote in ("JPY",) else 0.0001


# ------------ DATA FETCHING (TWELVE DATA) ------------

def fetch_fx_1min_twelvedata(pair: str, api_key: str) -> pd.DataFrame:
    """
    Fetch 1-minute FX data from Twelve Data.
    pair should be like 'EUR/USD'.
    Returns DataFrame with UTC datetime index and columns: open, high, low, close.
    """
    base, quote = pair.split("/")

    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": f"{base}/{quote}",
        "interval": "1min",
        "outputsize": 5000,   # enough for 48h of 1m data
        "apikey": api_key,
        "timezone": "UTC",
    }

    r = requests.get(url, params=params, timeout=30)
    data = r.json()

    if "values" not in data:
        raise ValueError(f"Unexpected Twelve Data response for {pair}: {data}")

    df = pd.DataFrame(data["values"])
    # Twelve Data returns strings; we convert
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df.set_index("datetime", inplace=True)
    # columns are 'open', 'high', 'low', 'close', 'volume'
    df[["open", "high", "low", "close"]] = df[["open", "high", "low", "close"]].astype(float)
    df = df.sort_index()
    return df[["open", "high", "low", "close"]]


def limit_to_lookback(df: pd.DataFrame, hours: int) -> pd.DataFrame:
    cutoff = df.index.max() - pd.Timedelta(hours=hours)
    return df[df.index >= cutoff]


def apply_day_date_filters(
    df: pd.DataFrame,
    allowed_weekdays: list[int],
    start_date,
    end_date,
    tz_str: str = "America/New_York",
) -> pd.DataFrame:
    """
    Filter by:
      - day of week (0=Mon..6=Sun) in New York time
      - optional start/end date (also New York date)
    """
    if df.empty:
        return df

    local_idx = df.index.tz_convert(tz_str)
    mask = pd.Series(True, index=df.index)

    if allowed_weekdays:
        wd = local_idx.weekday
        mask &= pd.Series(wd, index=df.index).isin(allowed_weekdays)

    if start_date or end_date:
        dates = local_idx.date
        if start_date:
            mask &= pd.Series(dates, index=df.index) >= start_date
        if end_date:
            mask &= pd.Series(dates, index=df.index) <= end_date

    return df[mask]


# ------------ PATTERN HELPERS ------------

def is_bearish_engulfing(prev_o, prev_c, o, c, strict: bool = True) -> bool:
    """
    Bearish engulfing:
      strict  : body fully engulfs previous body.
      relaxed : current bearish, closes below previous open (colour change + shift).
    """
    if strict:
        return (
            prev_c > prev_o and          # previous bullish
            c < o and                    # current bearish
            o >= prev_c and
            c <= prev_o
        )
    else:
        return (
            prev_c > prev_o and
            c < o and
            c <= prev_o                  # at least closes below prev open
        )


def is_bullish_engulfing(prev_o, prev_c, o, c, strict: bool = True) -> bool:
    """
    Bullish engulfing:
      strict  : body fully engulfs previous body.
      relaxed : current bullish, closes above previous open.
    """
    if strict:
        return (
            prev_c < prev_o and          # previous bearish
            c > o and                    # current bullish
            o <= prev_c and
            c >= prev_o
        )
    else:
        return (
            prev_c < prev_o and
            c > o and
            c >= prev_o                  # at least closes above prev open
        )


@dataclass
class FCRSetup:
    pair: str
    direction: str          # "long" or "short"
    fcr_time: pd.Timestamp
    fcr_high: float
    fcr_low: float
    break_time: pd.Timestamp
    fvg_low: float
    fvg_high: float
    retest_time: pd.Timestamp
    engulf_time: pd.Timestamp
    entry: float
    stop: float
    tp: float


# ------------ SESSION FILTERS ------------

def apply_session_filters_to_5m(
    df_5m: pd.DataFrame,
    use_session_first: bool,
    use_ny_open: bool,
    tz_str: str = "America/New_York",
) -> pd.DataFrame:
    """
    Returns a subset of df_5m containing only the FCR candles that match:
      - first 5m candle of each configured FX session, and/or
      - the 09:30–09:35 New York equity open candle.
    If both flags are False, returns df_5m unchanged.
    """

    if not use_session_first and not use_ny_open:
        return df_5m

    # Convert 5m index from UTC to New York time
    local_idx = df_5m.index.tz_convert(tz_str)
    local_times = pd.Index(local_idx.time)  # array of datetime.time objects

    mask = pd.Series(False, index=df_5m.index)

    if use_session_first:
        session_times = [t for _, t in SESSIONS]
        mask |= local_times.isin(session_times)

    if use_ny_open:
        mask |= local_times.isin([NY_EQUITY_OPEN_TIME])

    return df_5m[mask]


# ------------ CORE LOGIC (DETECTION) ------------

def detect_fcr_setups_for_pair(
    df_1m: pd.DataFrame,
    pair_name: str,
    use_session_first: bool = False,
    use_ny_open: bool = False,
    strict_engulf: bool = True,
    min_fvg_pips: float = 0.0,
) -> list[FCRSetup]:
    """
    Detect FCR setups in 1-minute data for a single pair.
    Returns a list of FCRSetup objects.
    """

    setups: list[FCRSetup] = []

    # Build 5-minute candles (FCR candles)
    df_5m_all = df_1m.resample("5T").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    ).dropna()

    # Apply session / NY-open filters to choose which 5m candles are FCR candidates
    df_5m = apply_session_filters_to_5m(
        df_5m_all,
        use_session_first=use_session_first,
        use_ny_open=use_ny_open,
    )

    if df_5m.empty:
        return setups

    # Pip size for FVG size filter
    quote = pair_name.split("/")[1]
    pip_val = pip_size_for_quote(quote)

    for fcr_time, row in df_5m.iterrows():
        fcr_high = row["high"]
        fcr_low = row["low"]

        # Define the M1 window after the FCR candle where we search
        start_t = fcr_time
        end_t = fcr_time + pd.Timedelta(minutes=FCR_SEARCH_WINDOW_MINUTES)
        m1_slice = df_1m[(df_1m.index >= start_t) & (df_1m.index <= end_t)]

        if len(m1_slice) < 5:
            continue

        idx = m1_slice.index

        # need i-1 and i+1 for FVG, plus candles after for retest/engulfing
        for i in range(1, len(m1_slice) - 2):
            t_break = idx[i]
            prev = m1_slice.iloc[i - 1]
            curr = m1_slice.iloc[i]
            nxt = m1_slice.iloc[i + 1]

            # ---- 1. detect break of FCR high/low ----
            broke_high = curr["high"] > fcr_high
            broke_low = curr["low"] < fcr_low

            if not broke_high and not broke_low:
                continue

            # ---- 2. detect FVG using candles (prev, curr, next) ----
            has_bearish_fvg = prev["low"] > nxt["high"]
            has_bullish_fvg = prev["high"] < nxt["low"]

            if broke_low and not has_bearish_fvg:
                continue
            if broke_high and not has_bullish_fvg:
                continue

            if broke_low:
                direction = "short"
                fvg_low = nxt["high"]
                fvg_high = prev["low"]
            else:
                direction = "long"
                fvg_low = prev["high"]
                fvg_high = nxt["low"]

            if fvg_high <= fvg_low:
                continue

            # Minimum fair value gap size in pips
            fvg_height = fvg_high - fvg_low
            if fvg_height < (min_fvg_pips * pip_val):
                continue

            # ---- 3. search forward for retest and engulfing ----
            m1_after_break = m1_slice.iloc[i + 2 :]

            retest_idx = None
            engulf_idx = None

            for j in range(1, len(m1_after_break)):
                candle = m1_after_break.iloc[j]

                # retest: price trades into FVG
                touched = (candle["low"] <= fvg_high) and (candle["high"] >= fvg_low)
                if not touched:
                    continue

                # engulfing at or right after retest
                prev_candle = m1_after_break.iloc[j - 1]
                if direction == "short":
                    if is_bearish_engulfing(
                        prev_candle["open"], prev_candle["close"],
                        candle["open"], candle["close"],
                        strict=strict_engulf,
                    ):
                        retest_idx = j
                        engulf_idx = j
                        break
                else:
                    if is_bullish_engulfing(
                        prev_candle["open"], prev_candle["close"],
                        candle["open"], candle["close"],
                        strict=strict_engulf,
                    ):
                        retest_idx = j
                        engulf_idx = j
                        break

            if retest_idx is None or engulf_idx is None:
                continue

            retest_time = m1_after_break.index[retest_idx]
            engulf_time = retest_time
            engulf_candle = m1_after_break.iloc[engulf_idx]
            prev_engulf = m1_after_break.iloc[engulf_idx - 1]

            if direction == "short":
                entry = engulf_candle["close"]
                stop = max(engulf_candle["high"], prev_engulf["high"])
                risk = stop - entry
                if risk <= 0:
                    continue
                tp = entry - 3 * risk
            else:
                entry = engulf_candle["close"]
                stop = min(engulf_candle["low"], prev_engulf["low"])
                risk = entry - stop
                if risk <= 0:
                    continue
                tp = entry + 3 * risk

            setup = FCRSetup(
                pair=pair_name,
                direction=direction,
                fcr_time=fcr_time,
                fcr_high=fcr_high,
                fcr_low=fcr_low,
                break_time=t_break,
                fvg_low=float(fvg_low),
                fvg_high=float(fvg_high),
                retest_time=retest_time,
                engulf_time=engulf_time,
                entry=float(entry),
                stop=float(stop),
                tp=float(tp),
            )
            setups.append(setup)

    return setups


# ------------ CHARTING ------------

def plot_fcr_setup_chart(
    api_key: str,
    row: pd.Series,
    minutes_before: int = 30,
    minutes_after: int = 30,
) -> go.Figure:
    """
    Fetches M1 data again for the row's pair and plots a candlestick chart
    around the engulfing time, with FCR levels, FVG, entry/stop/TP.
    """
    pair_name = row["pair"]

    df_1m = fetch_fx_1min_twelvedata(pair_name, api_key)

    engulf_time = pd.to_datetime(row["engulf_time_utc"])
    start = engulf_time - pd.Timedelta(minutes=minutes_before)
    end = engulf_time + pd.Timedelta(minutes=minutes_after)
    df = df_1m[(df_1m.index >= start) & (df_1m.index <= end)]

    fig = go.Figure(
        data=[
            go.Candlestick(
                x=df.index,
                open=df["open"],
                high=df["high"],
                low=df["low"],
                close=df["close"],
                name="M1",
            )
        ]
    )

    fcr_high = row["fcr_high"]
    fcr_low = row["fcr_low"]
    fvg_low = row["fvg_low"]
    fvg_high = row["fvg_high"]
    entry = row["entry"]
    stop = row["stop"]
    tp = row["tp_3R"]

    # Horizontal levels
    fig.add_hline(y=fcr_high, line_dash="dot", annotation_text="FCR high")
    fig.add_hline(y=fcr_low, line_dash="dot", annotation_text="FCR low")
    fig.add_hline(y=entry, line_dash="solid", annotation_text="Entry")
    fig.add_hline(y=stop, line_dash="dash", annotation_text="Stop")
    fig.add_hline(y=tp, line_dash="dash", annotation_text="TP 3R")

    # FVG shaded box (full x-range of chart)
    fig.add_shape(
        type="rect",
        x0=df.index.min(),
        x1=df.index.max(),
        y0=fvg_low,
        y1=fvg_high,
        fillcolor="rgba(0, 0, 255, 0.1)",
        line_width=0,
        layer="below",
    )

    # Vertical lines for FCR candle and engulf candle
    fig.add_vline(
        x=pd.to_datetime(row["fcr_time_utc"]),
        line_dash="dot",
        annotation_text="FCR 5m",
    )
    fig.add_vline(
        x=engulf_time,
        line_dash="dot",
        annotation_text="Engulf",
    )

    fig.update_layout(
        title=f"{pair_name} – FCR setup around {engulf_time} (UTC)",
        xaxis_title="Time (UTC)",
        yaxis_title="Price",
        xaxis_rangeslider_visible=False,
    )
    return fig


# ------------ STREAMLIT UI ------------

def main():
    st.title("First Candle Rule (FCR) Scanner – Twelve Data Edition")
    st.write(
        "Scans FX pairs for the First Candle Rule pattern over the last N hours "
        "using 1-minute data from Twelve Data."
    )

    api_key = st.text_input("Twelve Data API key", type="password")
    lookback_hours = st.number_input(
        "Lookback (hours)",
        min_value=1,
        max_value=240,
        value=DEFAULT_LOOKBACK_HOURS,
        step=1,
    )

    # --- Pair selection (default majors or custom) ---
    st.subheader("Pairs to scan")
    use_custom_pairs = st.checkbox(
        "Use custom pairs instead of default major USD pairs",
        value=False,
    )

    pairs_to_use = MAJOR_PAIRS

    if use_custom_pairs:
        custom_pairs_raw = st.text_input(
            "Enter pairs as comma-separated list (e.g. EUR/USD, GBP/USD, XAU/USD)",
            value="EUR/USD, GBP/USD, USD/JPY",
        )
        parsed = []
        for token in custom_pairs_raw.split(","):
            token = token.strip().upper()
            if not token:
                continue
            if "/" not in token:
                st.warning(f"Skipping invalid pair '{token}' (no / found)")
                continue
            base, quote = token.split("/", 1)
            base = base.strip()
            quote = quote.strip()
            if not base or not quote:
                st.warning(f"Skipping invalid pair '{token}'")
                continue
            parsed.append((base, quote))
        if parsed:
            pairs_to_use = parsed
        else:
            st.warning("No valid custom pairs parsed; falling back to default majors.")
            pairs_to_use = MAJOR_PAIRS

    st.caption(
        "Pairs that will be scanned: " +
        ", ".join([f"{b}/{q}" for b, q in pairs_to_use])
    )

    # --- Day-of-week filter ---
    st.subheader("Time filters")

    weekday_labels = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    selected_weekdays_labels = st.multiselect(
        "Limit to these weekdays (New York session time). Leave all selected to disable the filter.",
        options=weekday_labels,
        default=weekday_labels,  # by default, no restriction
    )
    # Map day names to weekday numbers (0=Mon..6=Sun)
    allowed_weekdays = [weekday_labels.index(d) for d in selected_weekdays_labels]

    # --- Date range filter ---
    use_date_filter = st.checkbox(
        "Filter by date range (New York calendar dates)",
        value=False,
    )
    start_date = end_date = None
    if use_date_filter:
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input("Start date")
        with col2:
            end_date = st.date_input("End date")

    # --- FVG / engulfing strictness ---
    st.subheader("Pattern sensitivity")

    min_fvg_pips = st.slider(
        "Minimum FVG size (in pips)",
        min_value=0.0,
        max_value=20.0,
        value=0.0,
        step=0.1,
        help="0 = accept all fair value gaps; increase to require bigger imbalances.",
    )

    strict_engulf = st.checkbox(
        "Strict engulfing (body must fully engulf previous candle body)",
        value=True,
    )

    # --- Session filters ---
    st.subheader("Session filters (New York time)")

    use_session_first = st.checkbox(
        "Only use FIRST 5-minute candle of each FX session "
        "(Asia, London, New York FX)",
        value=False,
    )
    use_ny_open = st.checkbox(
        "Include 09:30–09:35 New York equity open candle (FCR on 09:30 bar)",
        value=True,
    )

    st.caption(
        "Session open times (editable in code): " +
        ", ".join([f"{name}: {t.strftime('%H:%M')} NY" for name, t in SESSIONS]) +
        f"; NY equity open: {NY_EQUITY_OPEN_TIME.strftime('%H:%M')} NY."
    )

    if st.button("Run FCR scan", type="primary"):
        if not api_key:
            st.error("Please enter a Twelve Data API key.")
            return

        all_setups: list[FCRSetup] = []

        for base, quote in pairs_to_use:
            pair_name = f"{base}/{quote}"
            st.write(f"Fetching data for **{pair_name}** …")
            try:
                df_1m = fetch_fx_1min_twelvedata(pair_name, api_key)
            except Exception as e:
                st.error(f"Error fetching {pair_name}: {e}")
                continue

            df_1m = limit_to_lookback(df_1m, lookback_hours)
            df_1m = apply_day_date_filters(
                df_1m,
                allowed_weekdays=allowed_weekdays,
                start_date=start_date if use_date_filter else None,
                end_date=end_date if use_date_filter else None,
            )

            st.write(f"{pair_name}: {len(df_1m)} 1-minute candles after filters.")

            if df_1m.empty:
                st.warning(f"No data left for {pair_name} after filters.")
                continue

            setups = detect_fcr_setups_for_pair(
                df_1m,
                pair_name,
                use_session_first=use_session_first,
                use_ny_open=use_ny_open,
                strict_engulf=strict_engulf,
                min_fvg_pips=min_fvg_pips,
            )
            st.write(f"Found {len(setups)} FCR setups on {pair_name}.")
            all_setups.extend(setups)

        if not all_setups:
            st.warning("No FCR setups found in the selected window with current rules.")
            return

        # Convert to DataFrame for display / download
        rows = []
        for s in all_setups:
            rows.append(
                dict(
                    pair=s.pair,
                    direction=s.direction,
                    fcr_time_utc=s.fcr_time,
                    fcr_high=s.fcr_high,
                    fcr_low=s.fcr_low,
                    break_time_utc=s.break_time,
                    fvg_low=s.fvg_low,
                    fvg_high=s.fvg_high,
                    retest_time_utc=s.retest_time,
                    engulf_time_utc=s.engulf_time,
                    entry=s.entry,
                    stop=s.stop,
                    tp_3R=s.tp,
                )
            )
        df_out = pd.DataFrame(rows).sort_values(["pair", "fcr_time_utc"])

        st.subheader("Detected FCR Setups")
        st.dataframe(df_out, use_container_width=True)

        csv = df_out.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download results as CSV",
            csv,
            "fcr_setups.csv",
            "text/csv",
        )

        # ---- Chart preview section ----
        st.subheader("Visualise a specific setup")

        st.info(
            "Pick a pair and setup row, then click 'Show chart' to see the FCR "
            "structure on 1-minute candles."
        )

        pairs = df_out["pair"].unique().tolist()
        sel_pair = st.selectbox("Pair", pairs)

        df_pair = df_out[df_out["pair"] == sel_pair].reset_index(drop=True)

        if len(df_pair) == 0:
            st.warning("No setups for that pair.")
            return

        def format_option(i: int) -> str:
            r = df_pair.iloc[i]
            return (
                f"{i}: {r['direction']} | FCR {r['fcr_time_utc']} | "
                f"Engulf {r['engulf_time_utc']}"
            )

        selected_idx = st.selectbox(
            "Choose setup",
            options=list(range(len(df_pair))),
            format_func=format_option,
        )

        minutes_before = st.slider(
            "Minutes before engulf candle",
            min_value=5,
            max_value=120,
            value=30,
            step=5,
        )
        minutes_after = st.slider(
            "Minutes after engulf candle",
            min_value=5,
            max_value=120,
            value=30,
            step=5,
        )

        if st.button("Show chart for selected setup"):
            row = df_pair.iloc[selected_idx]
            fig = plot_fcr_setup_chart(
                api_key,
                row,
                minutes_before=minutes_before,
                minutes_after=minutes_after,
            )
            st.plotly_chart(fig, use_container_width=True)
            st.success("Chart rendered — compare this to your FCR playbook.")


if __name__ == "__main__":
    main()
                
      
