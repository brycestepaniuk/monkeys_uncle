import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio
import streamlit as st

# ---------- App config ----------
st.set_page_config(page_title="Invoice Unit Rate Over Time", page_icon="📈", layout="wide")

# ---------- Paths & constants ----------
DATA_PATH = Path("sourceData") / "alsco_master_invoices_cleaned.csv"

VALID_ITEMS = ["Mat", "Laundry Bag", "Gloves", "Bar Towel", "Apron", "Service Charge"]
SERVICE_ITEM = "Service Charge"
ALL_ITEMS = "All items"

SIDE_NOTE = (
    "Notes: Service Charge unit rate = flat fee (dollars). ‘All items’ excludes "
    "Service Charge from the quantity-weighted unit-rate calculation."
)

# ---------- Data loading & normalization ----------
@st.cache_data(show_spinner=False)
def load_raw_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path.resolve()}")
    df = pd.read_csv(path)
    # lowercase headers
    df.columns = [c.strip().lower() for c in df.columns]

    # Alias map → canonical headers used by this app
    aliases = {
        "invoicedate": ["invoicedate", "invoicedates", "invoice_date", "inv_date", "date"],
        "normalized_item": ["normalized_item", "normalizeditem", "item_normalized", "normalized"],
        "itemvalue": ["itemvalue", "item_value", "amount", "chargeamount", "extended_amount", "charge_amount"],
        "quantity": ["quantity", "qty", "qty_pieces", "pieces", "count", "qty_count"],
    }

    rename_map = {}
    for canonical, candidates in aliases.items():
        for cand in candidates:
            if cand in df.columns:
                rename_map[cand] = canonical
                break
    df = df.rename(columns=rename_map)

    required = {"invoicedate", "normalized_item", "itemvalue", "quantity"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            "CSV is missing required columns. Expected columns (any case): "
            "invoicedate, normalized_item, itemvalue, quantity. "
            f"Missing: {sorted(missing)}"
        )

    # Parse dates
    df["invoicedate"] = pd.to_datetime(df["invoicedate"], errors="coerce")
    return df


def _apply_row_filters(df: pd.DataFrame) -> pd.DataFrame:
    """
    Always-on filters:
      - keep only VALID_ITEMS; drop rows containing 'Invty' (case-insensitive)
      - itemvalue > 0 and not missing
      - non-service: quantity > 0; service: qty may be 0/NA (flat fee)
    """
    df = df.copy()

    # Exclude any "Invty" rows
    not_invty = ~df["normalized_item"].astype(str).str.contains("invty", case=False, na=False)
    is_valid_item = df["normalized_item"].isin(VALID_ITEMS)
    itemvalue_num = pd.to_numeric(df["itemvalue"], errors="coerce")
    has_value = itemvalue_num.gt(0)

    qty_num = pd.to_numeric(df["quantity"], errors="coerce")
    is_service = df["normalized_item"].eq(SERVICE_ITEM)
    qty_rule = np.where(is_service, True, qty_num.gt(0))

    keep = not_invty & is_valid_item & has_value & pd.Series(qty_rule, index=df.index)
    df = df[keep].copy()

    df["itemvalue"] = itemvalue_num.loc[df.index]
    df["quantity"] = qty_num.loc[df.index]
    return df


def _add_unit_rate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Unit rate ($):
      - Service Charge: unit_rate = itemvalue (flat per invoice)
      - Others:         unit_rate = itemvalue / quantity
    """
    df = df.copy()
    is_service = df["normalized_item"].eq(SERVICE_ITEM)
    df.loc[is_service, "unit_rate"] = df.loc[is_service, "itemvalue"]
    df.loc[~is_service, "unit_rate"] = df.loc[~is_service, "itemvalue"] / df.loc[~is_service, "quantity"]
    return df


def _flag_outliers_per_item(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-item IQR outlier flag on unit_rate: [Q1 - 1.5·IQR, Q3 + 1.5·IQR]
    """
    df = df.copy()
    stats = (
        df.groupby("normalized_item")["unit_rate"]
        .agg(Q1=lambda s: s.quantile(0.25), Q3=lambda s: s.quantile(0.75))
    )
    stats["IQR"] = stats["Q3"] - stats["Q1"]
    stats["lower"] = stats["Q1"] - 1.5 * stats["IQR"]
    stats["upper"] = stats["Q3"] + 1.5 * stats["IQR"]
    df = df.join(stats[["lower", "upper"]], on="normalized_item")
    df["is_outlier"] = (df["unit_rate"] < df["lower"]) | (df["unit_rate"] > df["upper"])
    return df


@st.cache_data(show_spinner=False)
def load_prepared_df(path: Path) -> pd.DataFrame:
    df = load_raw_csv(path)
    df = _apply_row_filters(df)
    df = _add_unit_rate(df)
    df = _flag_outliers_per_item(df)
    # ★ make year a nullable integer so it doesn't become float (2016.0)
    df["year"] = df["invoicedate"].dt.year.astype("Int64")
    return df


def series_for_selection(df: pd.DataFrame, item_choice: str, years: list[int], include_outliers: bool) -> pd.DataFrame:
    """
    Build a time series with columns: invoicedate, unit_rate

    Aggregation:
      - Single non-service item: qty-weighted per date = sum(itemvalue)/sum(quantity)
      - Service Charge: sum of flat fees per date
      - All items: qty-weighted across non-service items only (exclude Service Charge)
    """
    g = df.copy()

    if years:
        g = g[g["year"].isin(years)]
    if not include_outliers:
        g = g[~g["is_outlier"]]

    if item_choice == ALL_ITEMS:
        non_service = g[g["normalized_item"] != SERVICE_ITEM]
        if non_service.empty:
            return pd.DataFrame(columns=["invoicedate", "unit_rate"])
        agg = non_service.groupby("invoicedate", as_index=False).agg(
            itemvalue=("itemvalue", "sum"),
            quantity=("quantity", "sum"),
        )
        agg["unit_rate"] = agg["itemvalue"] / agg["quantity"]
        return agg[["invoicedate", "unit_rate"]].sort_values("invoicedate")

    # single item
    g = g[g["normalized_item"] == item_choice]
    if g.empty:
        return pd.DataFrame(columns=["invoicedate", "unit_rate"])

    if item_choice == SERVICE_ITEM:
        agg = g.groupby("invoicedate", as_index=False)["itemvalue"].sum().rename(columns={"itemvalue": "unit_rate"})
        return agg.sort_values("invoicedate")

    agg = g.groupby("invoicedate", as_index=False).agg(
        itemvalue=("itemvalue", "sum"),
        quantity=("quantity", "sum"),
    )
    agg["unit_rate"] = agg["itemvalue"] / agg["quantity"]
    return agg[["invoicedate", "unit_rate"]].sort_values("invoicedate")


def robust_min_max(values: pd.Series) -> tuple[float, float]:
    if values.empty:
        return 0.0, 1.0
    return float(max(0.0, np.nanmin(values))), float(np.nanmax(values))


# ---------- UI ----------
st.title("Invoice Unit Rate Over Time (Dollars)")

with st.sidebar:
    st.header("Filters")

    try:
        df_all = load_prepared_df(DATA_PATH)
    except Exception as e:
        st.error(str(e))
        st.stop()

    item_options = [ALL_ITEMS] + VALID_ITEMS
    item_choice = st.selectbox("Item:", options=item_options, index=0)

    # ★ build year options as real ints so UI shows 2016, not 2016.0
    year_options = sorted(int(y) for y in df_all["year"].dropna().unique())
    years_choice = st.multiselect("Year(s):", options=year_options, default=year_options)

    include_outliers = st.checkbox("Include outliers", value=False)

    st.caption(SIDE_NOTE)

# Build series
series = series_for_selection(df_all, item_choice, years_choice, include_outliers)
if series.empty:
    st.warning("No data matches the current filters.")
    st.stop()

# Dollar range slider
y_min, y_max = robust_min_max(series["unit_rate"])
lo_default = float(np.floor(y_min))
hi_default = float(np.ceil(y_max))
lo, hi = st.slider(
    "Unit-rate range ($)",
    min_value=float(np.floor(y_min)),
    max_value=float(np.ceil(y_max)),
    value=(lo_default, hi_default),
    step=0.5,
)
series = series[(series["unit_rate"] >= lo) & (series["unit_rate"] <= hi)]
if series.empty:
    st.warning("No points within the selected unit-rate range.")
    st.stop()

# Title label
series_title = f"All items (excludes {SERVICE_ITEM})" if item_choice == ALL_ITEMS else item_choice

# Plotly interactive line
fig = px.line(
    series,
    x="invoicedate",
    y="unit_rate",
    markers=True,
    labels={"invoicedate": "Invoice Date", "unit_rate": "Unit Rate ($)"},
    title=f"Unit Rate per Invoice Over Time — {series_title}",
)

# ★ keep titles and ticks visible: add room around the plot & set height
fig.update_layout(
    margin=dict(l=80, r=40, t=70, b=70),  # more breathing room for axis titles
    hovermode="x unified",
    showlegend=False,
    height=520,                             # a bit taller so labels don't crowd
)
fig.update_yaxes(tickprefix="$")
# (optional) if you ever want the x-axis ticks to show 4-digit years explicitly:
# fig.update_xaxes(tickformat="%Y")

st.plotly_chart(fig, use_container_width=True, theme=None)

# ---------- Download ----------
st.subheader("Download format:")
fmt = st.radio("", ["Single HTML (portable)", "ZIP (HTML + assets)"], horizontal=True, index=0)

def current_view_metadata() -> dict:
    return {
        "item": item_choice,
        "years": years_choice,
        "include_outliers": include_outliers,
        "unit_rate_range": [lo, hi],
        "points": int(series.shape[0]),
        "date_min": series["invoicedate"].min().date().isoformat(),
        "date_max": series["invoicedate"].max().date().isoformat(),
    }

# Render chart to a standalone HTML
html_str = pio.to_html(fig, full_html=True, include_plotlyjs="inline")

if fmt.startswith("Single"):
    st.download_button(
        "⬇️ Download interactive",
        data=html_str.encode("utf-8"),
        file_name=f"unit_rate_{series_title.replace(' ', '_').lower()}.html",
        mime="text/html",
    )
else:
    mem = io.BytesIO()
    with ZipFile(mem, mode="w", compression=ZIP_DEFLATED) as zf:
        zf.writestr("index.html", html_str)
        zf.writestr("assets/view_meta.json", json.dumps(current_view_metadata(), indent=2))
    mem.seek(0)
    st.download_button(
        "⬇️ Download interactive",
        data=mem,
        file_name=f"unit_rate_{series_title.replace(' ', '_').lower()}.zip",
        mime="application/zip",
    )

# ---------- Status strip ----------
points = len(series)
date_min = series["invoicedate"].min().date().isoformat()
date_max = series["invoicedate"].max().date().isoformat()
years_label = ", ".join(map(str, years_choice)) if years_choice else "—"
outlier_label = "included" if include_outliers else "excluded"

st.caption(
    f"Points shown: **{points}** | Date range: **{date_min} → {date_max}** | "
    f"Years: **{years_label}** | Outliers: **{outlier_label}**"
)
