import io
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Kindergarten Enrollment Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

YEARS = ["2019_2020", "2020_2021", "2021_2022", "2022_2023"]
YEAR_LABELS = {
    "2019_2020": "2019–2020",
    "2020_2021": "2020–2021",
    "2021_2022": "2021–2022",
    "2022_2023": "2022–2023",
}
GROUPS = ["Total", "Male", "Female"]
REQUIRED_COLUMNS = (
    ["Region_Code"]
    + [f"{group}_{year}" for group in GROUPS for year in YEARS]
)

# ---------- Styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f5f7fb; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1500px; }
[data-testid="stSidebar"] { background: #101c35; }
[data-testid="stSidebar"] * { color: #edf3ff !important; }
[data-testid="stSidebar"] [data-baseweb="select"] * { color: #17243b !important; }
.hero {
    background: linear-gradient(115deg, #14294d 0%, #244b78 58%, #347f91 100%);
    padding: 28px 32px; border-radius: 20px; color: white; margin-bottom: 22px;
    box-shadow: 0 12px 30px rgba(23, 48, 83, .12);
}
.hero h1 { font-family: 'Manrope', sans-serif; font-size: 31px; margin: 0 0 7px 0; color: white; }
.hero p { margin: 0; color: #dce9f7; font-size: 14px; }
.eyebrow { text-transform: uppercase; letter-spacing: 1.8px; font-size: 10px; font-weight: 700; color: #b9d8e9; margin-bottom: 8px; }
.section-title { font-family: 'Manrope', sans-serif; font-size: 19px; font-weight: 800; color: #172b4d; margin: 12px 0 3px; }
.section-sub { color: #718096; font-size: 12px; margin-bottom: 12px; }
.metric-card {
    background: white; border: 1px solid #e8edf5; border-radius: 15px;
    padding: 17px 18px; min-height: 112px; box-shadow: 0 4px 16px rgba(26,48,82,.035);
}
.metric-label { color: #748198; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: .7px; }
.metric-value { color: #172b4d; font-family: 'Manrope', sans-serif; font-size: 27px; font-weight: 800; margin-top: 7px; }
.metric-note { color: #8290a4; font-size: 11px; margin-top: 2px; }
.panel {
    background: white; border: 1px solid #e8edf5; border-radius: 16px;
    padding: 17px 18px; box-shadow: 0 4px 16px rgba(26,48,82,.035);
}
div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

def load_csv(uploaded_file):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    default_path = Path(__file__).parent / "kindergarten_enrolment.csv"
    return pd.read_csv(default_path)

def validate_dataset(frame):
    missing = [col for col in REQUIRED_COLUMNS if col not in frame.columns]
    if missing:
        return False, missing
    return True, []

def year_column(group, year):
    return f"{group}_{year}"

def fmt_value(value):
    if pd.isna(value):
        return "—"
    return f"{value:,.2f}"

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 🎓 KinderInsights")
    st.caption("Kindergarten enrollment data explorer")
    st.markdown("---")
    st.markdown("### Data source")
    uploaded = st.file_uploader("Upload a replacement CSV", type=["csv"])
    st.caption("The bundled dataset is used unless you upload another CSV.")
    st.markdown("---")
    st.markdown("### Dashboard filters")

try:
    raw = load_csv(uploaded)
except Exception as exc:
    st.error(f"Unable to read the CSV file: {exc}")
    st.stop()

valid, missing_columns = validate_dataset(raw)
if not valid:
    st.error("The uploaded CSV does not match the expected dataset structure.")
    st.write("Missing required columns:", missing_columns)
    st.stop()

df = raw.copy()
df["Region_Code"] = df["Region_Code"].astype(str)
for col in REQUIRED_COLUMNS[1:]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

regions = sorted(df["Region_Code"].dropna().unique().tolist())
with st.sidebar:
    selected_regions = st.multiselect("Select region code(s)", regions, default=regions)
    selected_years = st.multiselect(
        "Select academic year(s)",
        YEARS,
        default=YEARS,
        format_func=lambda x: YEAR_LABELS[x],
    )
    selected_group = st.selectbox("Main measure", GROUPS, index=0)
    st.markdown("---")
    st.caption("Source: kindergarten_enrolment.csv")
    st.caption("Values are displayed as recorded in the source dataset.")

filtered = df[df["Region_Code"].isin(selected_regions)].copy()
if not selected_years:
    st.warning("Select at least one academic year in the sidebar.")
    st.stop()
if filtered.empty:
    st.warning("No records match the selected region filters.")
    st.stop()

# ---------- Header ----------
st.markdown("""
<div class="hero">
  <div class="eyebrow">Education data • Regional overview</div>
  <h1>Kindergarten Enrollment Analytics</h1>
  <p>Explore regional enrollment patterns, compare reported values by sex, and review changes across academic years.</p>
</div>
""", unsafe_allow_html=True)

latest_year = selected_years[-1]
latest_total_col = year_column("Total", latest_year)
latest_male_col = year_column("Male", latest_year)
latest_female_col = year_column("Female", latest_year)

def metric_card(label, value, note):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True
    )

c1, c2, c3, c4 = st.columns(4)
with c1:
    metric_card("Region records", f"{len(filtered):,}", "Rows in current selection")
with c2:
    metric_card("Academic years", f"{len(selected_years)}", "Years selected")
with c3:
    avg = filtered[latest_total_col].mean()
    metric_card(f"Average total • {YEAR_LABELS[latest_year]}", fmt_value(avg), "Mean of reported regional values")
with c4:
    metric_card("Dataset columns", f"{len(raw.columns)}", "Fields in source CSV")

# ---------- Trend chart ----------
st.markdown('<div class="section-title">Enrollment trend</div>', unsafe_allow_html=True)
st.markdown('<div class="section-sub">Average reported value across the selected regions.</div>', unsafe_allow_html=True)

trend_rows = []
for year in selected_years:
    for group in GROUPS:
        col = year_column(group, year)
        trend_rows.append({
            "Academic year": YEAR_LABELS[year],
            "Group": group,
            "Average reported value": filtered[col].mean()
        })
trend = pd.DataFrame(trend_rows)
trend_chart = px.line(
    trend, x="Academic year", y="Average reported value", color="Group",
    markers=True, color_discrete_map={"Total": "#285a8e", "Male": "#e39a48", "Female": "#2b9b8f"}
)
trend_chart.update_layout(
    template="plotly_white", height=370, margin=dict(l=10, r=10, t=25, b=10),
    legend_title_text="", hovermode="x unified",
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
)
st.plotly_chart(trend_chart, use_container_width=True)

# ---------- Comparison charts ----------
left, right = st.columns(2)
with left:
    st.markdown('<div class="section-title">Male and female comparison</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Average reported values by academic year.</div>', unsafe_allow_html=True)
    gender_rows = []
    for year in selected_years:
        for group in ["Male", "Female"]:
            gender_rows.append({
                "Academic year": YEAR_LABELS[year],
                "Group": group,
                "Average reported value": filtered[year_column(group, year)].mean()
            })
    gender_df = pd.DataFrame(gender_rows)
    gender_chart = px.bar(
        gender_df, x="Academic year", y="Average reported value", color="Group",
        barmode="group", color_discrete_map={"Male": "#e39a48", "Female": "#2b9b8f"}
    )
    gender_chart.update_layout(template="plotly_white", height=350, margin=dict(l=5,r=5,t=15,b=5),
                               legend_title_text="", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(gender_chart, use_container_width=True)

with right:
    st.markdown('<div class="section-title">Regional comparison</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Regions ranked by the selected measure and latest selected year.</div>', unsafe_allow_html=True)
    ranking = filtered[["Region_Code", latest_total_col, latest_male_col, latest_female_col]].copy()
    ranking = ranking.rename(columns={
        latest_total_col: "Total", latest_male_col: "Male", latest_female_col: "Female"
    })
    ranking = ranking.sort_values(selected_group, ascending=False)
    regional_chart = px.bar(
        ranking.head(15).sort_values(selected_group),
        x=selected_group, y="Region_Code", orientation="h",
        color=selected_group, color_continuous_scale=["#d8e9f0", "#285a8e"]
    )
    regional_chart.update_layout(template="plotly_white", height=350, margin=dict(l=5,r=5,t=15,b=5),
                                 coloraxis_showscale=False, yaxis_title="Region code",
                                 xaxis_title="Reported value", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(regional_chart, use_container_width=True)

# ---------- Data table ----------
st.markdown('<div class="section-title">Regional data explorer</div>', unsafe_allow_html=True)
st.markdown('<div class="section-sub">Search, sort, and inspect the records included in the current region selection.</div>', unsafe_allow_html=True)

search_text = st.text_input("Search region code", placeholder="Type a region code...")
table_df = filtered.copy()
if search_text.strip():
    table_df = table_df[table_df["Region_Code"].str.contains(search_text.strip(), case=False, na=False)]

display_cols = ["Region_Code"] + [
    year_column(group, year) for group in GROUPS for year in selected_years
]
display_df = table_df[display_cols].rename(columns={
    col: f"{group} ({YEAR_LABELS[year]})"
    for group in GROUPS for year in selected_years
    for col in [year_column(group, year)]
})
st.dataframe(display_df, use_container_width=True, hide_index=True, height=390)

csv_bytes = display_df.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇ Download filtered data as CSV",
    data=csv_bytes,
    file_name="kindergarten_enrollment_filtered.csv",
    mime="text/csv",
    use_container_width=False,
)

with st.expander("About this dashboard and its data"):
    st.write(
        "This dashboard reads the kindergarten enrollment CSV and summarizes the values "
        "provided for each Region_Code across four academic years. It does not add region "
        "names or interpret the numeric values as headcounts. Check the original dataset "
        "documentation for the exact definition and unit of each measure."
    )
    st.write(f"Current dataset size: {len(raw):,} rows × {len(raw.columns):,} columns.")
    st.write("Required fields:", ", ".join(REQUIRED_COLUMNS))
