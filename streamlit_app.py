import pandas as pd
import streamlit as st

st.set_page_config(page_title="Kindergarten Enrolment Dashboard", layout="wide")
st.title("Kindergarten Enrolment Overview")


@st.cache_data
def load_data(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


try:
    df = load_data("kindergarten_enrolment.csv")
except FileNotFoundError:
    st.error("Could not find `kindergarten_enrolment.csv` in the repository root.")
    st.stop()

st.subheader("Dataset Preview")
st.dataframe(df.head(50), use_container_width=True)

st.subheader("Quick Summary")
col1, col2 = st.columns(2)
col1.metric("Total Rows", f"{len(df):,}")
col2.metric("Total Columns", f"{len(df.columns):,}")

numeric_cols = df.select_dtypes(include="number").columns.tolist()
categorical_cols = [c for c in df.columns if c not in numeric_cols]

if categorical_cols and numeric_cols:
    st.subheader("Group Breakdown")
    selected_cat = st.selectbox("Group by column", categorical_cols)
    selected_num = st.selectbox("Sum numeric column", numeric_cols)

    grouped = (
        df.groupby(selected_cat, dropna=False)[selected_num]
        .sum()
        .reset_index()
        .sort_values(selected_num, ascending=False)
    )
    st.bar_chart(grouped, x=selected_cat, y=selected_num)
elif numeric_cols:
    st.subheader("Numeric Column Summary")
    st.write(df[numeric_cols].describe())
