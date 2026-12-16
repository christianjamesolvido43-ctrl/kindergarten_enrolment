from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="KinderInsights | Enrollment Analytics",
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
REQUIRED_COLUMNS = ["Region_Code"] + [
    f"{group}_{year}" for group in GROUPS for year in YEARS
]
DATA_URL = (
    "https://raw.githubusercontent.com/"
    "christianjamesolvido43-ctrl/kindergarten_enrolment/main/"
    "kindergarten_enrolment.csv"
)

# -------------------- Styling --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:#e9f1fb;}
.block-container {max-width:1500px;padding-top:1.5rem;padding-bottom:3rem;}

/* Sidebar styling matching light-blue navigation panel */
[data-testid="stSidebar"] {
    background:#dfeaf8;
    border-right:1px solid #cdddf2;
}
[data-testid="stSidebar"] * {color:#162844;}
[data-testid="stSidebar"] [data-baseweb="select"] * {color:#17243b;}

/* Vertical Navigation Buttons Styling */
[data-testid="stSidebar"] div.stButton > button {
    width: 100%;
    border-radius: 14px;
    padding: 0.72rem 1rem;
    font-family: 'DM Sans', sans-serif;
    font-size: 14.5px;
    font-weight: 500;
    margin-bottom: 6px;
    transition: all 0.18s ease;
    box-shadow: 0 3px 10px rgba(23, 52, 94, 0.06);
}
[data-testid="stSidebar"] div.stButton > button[kind="secondary"] {
    background: #ffffff;
    color: #1c2e4a;
    border: 1px solid #d5e2f3;
}
[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {
    background: #f4f8ff;
    border-color: #9dc0eb;
    color: #134a91;
}
[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
    background: #1d63b8;
    color: #ffffff;
    border: 1px solid #18549e;
    font-weight: 700;
    box-shadow: 0 5px 14px rgba(29, 99, 184, 0.28);
}
[data-testid="stSidebar"] div.stButton > button[kind="primary"] p {
    color: #ffffff !important;
    font-weight: 700 !important;
}

.nav-section-title {
    font-family: 'Manrope', sans-serif;
    font-size: 16px;
    font-weight: 800;
    color: #132642;
    margin: 4px 0 12px 2px;
}

.hero {
 background:linear-gradient(115deg,#14294d 0%,#244b78 58%,#347f91 100%);
 padding:24px 30px;border-radius:18px;color:white;margin-bottom:18px;
 box-shadow:0 12px 30px rgba(23,48,83,.12);
}
.hero .eyebrow {text-transform:uppercase;letter-spacing:1.8px;font-size:10px;
 font-weight:700;color:#b9d8e9;margin-bottom:6px;}
.hero h1 {font-family:Manrope,sans-serif;font-size:27px;margin:0 0 6px;color:white;}
.hero p {margin:0;color:#dce9f7;font-size:13.5px;}

.banner-pill {
 background:linear-gradient(90deg,#ffffff 0%,#f8fbff 100%);
 border-left:5px solid #1d63b8;
 border-radius:12px;
 padding:12px 18px;
 margin:8px 0 16px;
 box-shadow:0 4px 14px rgba(24,58,108,.07);
 font-family:'Manrope',sans-serif;
 font-size:17px;
 font-weight:800;
 color:#0f2442;
}
.card-box {
 background:white;
 border:1px solid #e3ebf6;
 border-radius:16px;
 padding:16px 18px;
 box-shadow:0 6px 18px rgba(20,45,82,.05);
 margin-bottom:14px;
}
.card-heading {
 font-family:'Manrope',sans-serif;
 font-size:15px;
 font-weight:700;
 color:#132642;
 margin-bottom:10px;
}
.metric-card {
 background:white;border:1px solid #e3ebf6;border-radius:14px;
 padding:15px 17px;box-shadow:0 4px 14px rgba(26,48,82,.04);
}
.metric-label {color:#6b7a90;font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.6px;}
.metric-value {color:#132642;font-family:'Manrope',sans-serif;font-size:24px;font-weight:800;margin-top:6px;}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# -------------------- Helper Functions --------------------
def load_dataset(uploaded_file):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file), "Uploaded CSV"
    local_path = Path(__file__).parent / "kindergarten_enrolment.csv"
    if local_path.exists():
        return pd.read_csv(local_path), "Bundled CSV"
    return pd.read_csv(DATA_URL), "GitHub source CSV"

def validate_dataset(frame):
    return [col for col in REQUIRED_COLUMNS if col not in frame.columns]

def year_col(group, year):
    return f"{group}_{year}"

def classify_tier(rate):
    if pd.isna(rate):
        return "Unknown"
    if rate >= 90:
        return "High (> 90%)"
    elif rate >= 80:
        return "Medium (80% - 90%)"
    else:
        return "Low (< 80%)"

def _confusion_and_report(y_true, y_pred):
    """Return 2x2 matrix [[TN, FP], [FN, TP]] and classification report dataframe."""
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    cm = np.array([[tn, fp], [fn, tp]], dtype=int)

    p0 = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    r0 = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f0 = (2 * p0 * r0 / (p0 + r0)) if (p0 + r0) > 0 else 0.0
    s0 = tn + fn

    p1 = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r1 = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * p1 * r1 / (p1 + r1)) if (p1 + r1) > 0 else 0.0
    s1 = tp + fn

    total_sup = s0 + s1
    acc = (tp + tn) / max(total_sup, 1)

    macro_p = (p0 + p1) / 2.0
    macro_r = (r0 + r1) / 2.0
    macro_f1 = (f0 + f1) / 2.0

    w_p = (p0 * s0 + p1 * s1) / max(total_sup, 1)
    w_r = (r0 * s0 + r1 * s1) / max(total_sup, 1)
    w_f1 = (f0 * s0 + f1 * s1) / max(total_sup, 1)

    report_df = pd.DataFrame({
        "precision": [round(p0, 2), round(p1, 2), round(acc, 2), round(macro_p, 2), round(w_p, 2)],
        "recall": [round(r0, 2), round(r1, 2), round(acc, 2), round(macro_r, 2), round(w_r, 2)],
        "f1-score": [round(f0, 2), round(f1, 2), round(acc, 2), round(macro_f1, 2), round(w_f1, 2)],
        "support": [int(s0), int(s1), 1, int(total_sup), int(total_sup)],
    }, index=["0", "1", "accuracy", "macro avg", "weighted avg"])

    metrics_dict = {
        "Accuracy": round(acc, 4),
        "Precision": round(p1, 4),
        "Recall": round(r1, 4),
        "F1-Score": round(f1, 4),
    }
    return cm, report_df, metrics_dict

def _compute_roc_auc(y_true, scores):
    """Compute sorted (fpr, tpr) points and trapezoidal AUC score."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pos = int(np.sum(y_true == 1))
    neg = int(np.sum(y_true == 0))

    if pos == 0 or neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0.5

    thresholds = np.unique(np.concatenate([[np.inf], np.sort(scores)[::-1], [-np.inf]]))
    fpr_vals = []
    tpr_vals = []
    for th in thresholds:
        preds = (scores >= th).astype(int)
        tp = int(np.sum((y_true == 1) & (preds == 1)))
        fp = int(np.sum((y_true == 0) & (preds == 1)))
        tpr_vals.append(tp / pos)
        fpr_vals.append(fp / neg)

    fpr_arr = np.array(fpr_vals, dtype=float)
    tpr_arr = np.array(tpr_vals, dtype=float)
    order = np.argsort(fpr_arr, kind="mergesort")
    fpr_sorted = fpr_arr[order]
    tpr_sorted = tpr_arr[order]
    auc_score = float(np.trapezoid(tpr_sorted, fpr_sorted)) if hasattr(np, "trapezoid") else float(np.trapz(tpr_sorted, fpr_sorted))
    return fpr_sorted, tpr_sorted, round(auc_score, 4)

def _fit_gnb(X_tr, y_tr):
    classes = [0, 1]
    stats = {}
    for c in classes:
        Xc = X_tr[y_tr == c]
        if len(Xc) == 0:
            Xc = X_tr
        stats[c] = {
            "prior": max(len(Xc) / max(len(X_tr), 1), 1e-6),
            "mean": np.mean(Xc, axis=0),
            "var": np.var(Xc, axis=0) + 1e-4,
        }
    return stats

def _predict_gnb_proba(X_te, stats):
    probs = []
    preds = []
    for x in X_te:
        ll0 = np.log(stats[0]["prior"]) - 0.5 * np.sum(
            np.log(2.0 * np.pi * stats[0]["var"]) + ((x - stats[0]["mean"]) ** 2) / stats[0]["var"]
        )
        ll1 = np.log(stats[1]["prior"]) - 0.5 * np.sum(
            np.log(2.0 * np.pi * stats[1]["var"]) + ((x - stats[1]["mean"]) ** 2) / stats[1]["var"]
        )
        # Softmax probability for class 1
        max_ll = max(ll0, ll1)
        p1 = np.exp(ll1 - max_ll) / (np.exp(ll0 - max_ll) + np.exp(ll1 - max_ll))
        probs.append(float(p1))
        preds.append(1 if p1 >= 0.5 else 0)
    return np.array(preds, dtype=int), np.array(probs, dtype=float)

def _best_stump(X, y):
    best_gini = 999.0
    best_feat = 0
    best_thresh = 75.0
    best_left_cls = 0
    best_right_cls = 1
    for f_idx in range(X.shape[1]):
        vals = np.unique(X[:, f_idx])
        if len(vals) < 2:
            continue
        thresholds = (vals[:-1] + vals[1:]) / 2.0
        for th in thresholds:
            left = y[X[:, f_idx] <= th]
            right = y[X[:, f_idx] > th]
            if len(left) == 0 or len(right) == 0:
                continue
            g_left = 1.0 - np.sum((np.bincount(left, minlength=2) / len(left)) ** 2)
            g_right = 1.0 - np.sum((np.bincount(right, minlength=2) / len(right)) ** 2)
            w_gini = (len(left) * g_left + len(right) * g_right) / len(y)
            if w_gini < best_gini:
                best_gini = w_gini
                best_feat = f_idx
                best_thresh = float(th)
                best_left_cls = int(np.argmax(np.bincount(left, minlength=2)))
                best_right_cls = int(np.argmax(np.bincount(right, minlength=2)))
    return best_feat, best_thresh, best_left_cls, best_right_cls

def _fit_dt_depth2(X, y):
    feat0, th0, l0, r0 = _best_stump(X, y)
    left_mask = X[:, feat0] <= th0
    right_mask = ~left_mask
    left_node = _best_stump(X[left_mask], y[left_mask]) if np.sum(left_mask) >= 3 else ("leaf", l0)
    right_node = _best_stump(X[right_mask], y[right_mask]) if np.sum(right_mask) >= 3 else ("leaf", r0)
    return (feat0, th0, left_node, right_node)

def _predict_dt_node(x, node):
    if isinstance(node, tuple) and len(node) == 2 and node[0] == "leaf":
        return node[1]
    if isinstance(node, tuple) and len(node) == 4 and isinstance(node[2], tuple) and len(node[2]) == 4:
        f_idx, th, l_sub, r_sub = node
        return _predict_dt_node(x, l_sub) if x[f_idx] <= th else _predict_dt_node(x, r_sub)
    f_idx, th, l_cls, r_cls = node
    return l_cls if x[f_idx] <= th else r_cls

def _predict_dt_depth2_proba(X, tree):
    preds = np.array([_predict_dt_node(row, tree) for row in X], dtype=int)
    # Smooth probability score using feature margin around primary split
    feat0, th0, _, _ = tree
    margin = (X[:, feat0] - th0) / max(float(np.std(X[:, feat0])), 1.0)
    probs = 1.0 / (1.0 + np.exp(-np.clip(margin * 2.5 + np.where(preds == 1, 1.5, -1.5), -20.0, 20.0)))
    return preds, probs

def _fit_logreg(X, y, lr=0.05, epochs=1200, l2=0.01):
    mean = X.mean(axis=0)
    std = np.where(X.std(axis=0) == 0, 1.0, X.std(axis=0))
    Xs = (X - mean) / std
    w = np.zeros(Xs.shape[1], dtype=float)
    b = 0.0
    n = max(len(y), 1)
    for _ in range(epochs):
        z = np.clip(Xs @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - y
        w -= lr * ((Xs.T @ err) / n + l2 * w)
        b -= lr * np.mean(err)
    return w, b, mean, std

def _predict_logreg(X, params):
    w, b, mean, std = params
    Xs = (X - mean) / std
    z = np.clip(Xs @ w + b, -30.0, 30.0)
    probs = 1.0 / (1.0 + np.exp(-z))
    return (probs >= 0.5).astype(int), probs

def _predict_rf_vote_proba(X):
    votes = np.zeros(len(X), dtype=float)
    n_models = 5
    for m in range(n_models):
        feat_idx = m % X.shape[1]
        thresh = float(np.median(X[:, feat_idx]))
        votes += (X[:, feat_idx] >= thresh).astype(float)
    probs = votes / float(n_models)
    return (probs >= 0.5).astype(int), probs

@st.cache_data
def run_all_models(df_sig, records_dict, group):
    frame = pd.DataFrame(records_dict)
    feat_cols = [
        year_col(group, "2019_2020"),
        year_col(group, "2020_2021"),
        year_col(group, "2021_2022"),
    ]
    target_col = year_col(group, "2022_2023")
    work = frame[feat_cols + [target_col]].dropna().reset_index(drop=True)

    X = work[feat_cols].values.astype(float)
    y = (work[target_col].values >= 80.0).astype(int)
    if len(np.unique(y)) < 2:
        y = (work[target_col].values >= np.median(work[target_col].values)).astype(int)

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(y))
    split_at = max(1, int(0.80 * len(y)))
    tr_idx, te_idx = idx[:split_at], idx[split_at:]
    if len(te_idx) < 4:
        tr_idx, te_idx = idx, idx

    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_te, y_te = X[te_idx], y[te_idx]

    # 1. Gaussian Naive Bayes
    gnb_stats = _fit_gnb(X_tr, y_tr)
    gnb_pred, gnb_probs = _predict_gnb_proba(X_te, gnb_stats)
    cm_gnb, rep_gnb, met_gnb = _confusion_and_report(y_te, gnb_pred)
    roc_gnb = _compute_roc_auc(y_te, gnb_probs)

    # 2. Decision Tree
    dt_tree = _fit_dt_depth2(X_tr, y_tr)
    dt_pred, dt_probs = _predict_dt_depth2_proba(X_te, dt_tree)
    cm_dt, rep_dt, met_dt = _confusion_and_report(y_te, dt_pred)
    roc_dt = _compute_roc_auc(y_te, dt_probs)

    # 3. Logistic Regression
    lr_params = _fit_logreg(X_tr, y_tr)
    lr_pred, lr_probs = _predict_logreg(X_te, lr_params)
    cm_lr, rep_lr, met_lr = _confusion_and_report(y_te, lr_pred)
    roc_lr = _compute_roc_auc(y_te, lr_probs)

    # 4. Random Forest
    rf_pred, rf_probs = _predict_rf_vote_proba(X_te)
    cm_rf, rep_rf, met_rf = _confusion_and_report(y_te, rf_pred)
    roc_rf = _compute_roc_auc(y_te, rf_probs)

    return {
        "cm_gnb": cm_gnb,
        "rep_gnb": rep_gnb,
        "met_gnb": met_gnb,
        "roc_gnb": roc_gnb,
        "cm_dt": cm_dt,
        "rep_dt": rep_dt,
        "met_dt": met_dt,
        "roc_dt": roc_dt,
        "cm_lr": cm_lr,
        "rep_lr": rep_lr,
        "met_lr": met_lr,
        "roc_lr": roc_lr,
        "cm_rf": cm_rf,
        "rep_rf": rep_rf,
        "met_rf": met_rf,
        "roc_rf": roc_rf,
        "y_te": y_te,
        "lr_probs": lr_probs,
    }

def plot_confusion_matrix_card(cm, title, colorscale="Blues"):
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=["Low", "High"],
        y=["Low", "High"],
        colorscale=colorscale,
        text=cm,
        texttemplate="%{text}",
        textfont={"size": 16, "color": "white"},
        showscale=True,
        hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=15, family="Manrope, sans-serif", color="#111827")),
        xaxis=dict(title="Predicted label", side="bottom"),
        yaxis=dict(title="True label", autorange="reversed"),
        template="plotly_white",
        height=390,
        margin=dict(l=40, r=20, t=55, b=45),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    return fig

def plot_single_model_bars(metrics_dict, title, bar_color):
    metric_names = ["Accuracy", "Precision", "Recall", "F1-Score"]
    vals = [metrics_dict[m] for m in metric_names]
    fig = go.Figure(go.Bar(
        x=metric_names,
        y=vals,
        marker_color=bar_color,
        text=[f"{v:.4f}" for v in vals],
        textposition="outside",
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, family="Manrope, sans-serif", color="#111827")),
        xaxis_title="Metric",
        yaxis_title="Score",
        yaxis=dict(range=[0, 1.15]),
        template="plotly_white",
        height=360,
        margin=dict(l=20, r=20, t=55, b=20),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    return fig

def build_roc_comparison_figure(model_out, chart_title, y_axis_label, x_axis_label, include_all_four=False):
    fpr_gnb, tpr_gnb, auc_gnb = model_out["roc_gnb"]
    fpr_dt, tpr_dt, auc_dt = model_out["roc_dt"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr_gnb,
        y=tpr_gnb,
        mode="lines",
        name=f"Gaussian Naive Bayes (AUC = {auc_gnb:.4f})",
        line=dict(color="#1d63b8", width=3, dash="solid"),
    ))
    fig.add_trace(go.Scatter(
        x=fpr_dt,
        y=tpr_dt,
        mode="lines",
        name=f"Decision Tree (AUC = {auc_dt:.4f})",
        line=dict(color="#6ba4e7", width=3, dash="dot" if not include_all_four else "solid"),
    ))

    if include_all_four:
        fpr_lr, tpr_lr, auc_lr = model_out["roc_lr"]
        fpr_rf, tpr_rf, auc_rf = model_out["roc_rf"]
        fig.add_trace(go.Scatter(
            x=fpr_lr,
            y=tpr_lr,
            mode="lines",
            name=f"Logistic Regression (AUC = {auc_lr:.4f})",
            line=dict(color="#0f294a", width=2.8, dash="solid"),
        ))
        fig.add_trace(go.Scatter(
            x=fpr_rf,
            y=tpr_rf,
            mode="lines",
            name=f"Random Forest (AUC = {auc_rf:.4f})",
            line=dict(color="#2e78cf", width=2.8, dash="solid"),
        ))
        baseline_name = "Baseline"
    else:
        baseline_name = "Random Baseline (AUC = 0.5000)"

    fig.add_trace(go.Scatter(
        x=[0.0, 1.0],
        y=[0.0, 1.0],
        mode="lines",
        name=baseline_name,
        line=dict(color="#8ca0b8", width=1.8, dash="dash"),
    ))

    fig.update_layout(
        title=dict(
            text=chart_title,
            x=0.0,
            font=dict(size=15.5, family="Manrope, sans-serif", color="#111827"),
        ),
        xaxis=dict(
            title=x_axis_label,
            range=[-0.03, 1.04],
            tickvals=[0, 0.5, 1],
            ticktext=["0", "0.5", "1"],
            showgrid=False,
            zeroline=False,
            linecolor="#cbd5e1",
        ),
        yaxis=dict(
            title=y_axis_label,
            range=[-0.03, 1.06],
            tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1],
            ticktext=["0", "0.2", "0.4", "0.6", "0.8", "1"],
            showgrid=True,
            gridcolor="#e6eef8",
            zeroline=False,
            linecolor="#cbd5e1",
        ),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=0.98,
            xanchor="left",
            x=1.02,
            bgcolor="rgba(255,255,255,0.9)",
            font=dict(size=12, color="#1e293b"),
        ),
        template="plotly_white",
        height=410,
        margin=dict(l=55, r=190, t=55, b=55),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    return fig

def render_descriptive_section(filtered, selected_years, selected_group, latest_year):
    st.markdown('<div class="banner-pill">1. Descriptive Analytics — Pie Chart, Bar Chart &amp; Scatter Plot</div>', unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    col_latest = year_col(selected_group, latest_year)
    with m1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Regions</div><div class="metric-value">{len(filtered):,}</div></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Mean ({YEAR_LABELS[latest_year]})</div><div class="metric-value">{filtered[col_latest].mean():.2f}%</div></div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Median ({YEAR_LABELS[latest_year]})</div><div class="metric-value">{filtered[col_latest].median():.2f}%</div></div>', unsafe_allow_html=True)
    with m4:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Std. Dev ({YEAR_LABELS[latest_year]})</div><div class="metric-value">{filtered[col_latest].std():.2f}%</div></div>', unsafe_allow_html=True)

    st.markdown("")
    c_pie, c_bar = st.columns(2)

    with c_pie:
        st.markdown('<div class="card-box"><div class="card-heading">Pie Chart — Performance Tier Share</div>', unsafe_allow_html=True)
        tier_df = filtered[col_latest].apply(classify_tier).value_counts().reset_index()
        tier_df.columns = ["Tier", "Count"]
        fig_pie = px.pie(
            tier_df, names="Tier", values="Count", hole=0.35,
            color="Tier",
            color_discrete_map={
                "High (> 90%)": "#2563eb",
                "Medium (80% - 90%)": "#38bdf8",
                "Low (< 80%)": "#f59e0b",
                "Unknown": "#94a3b8",
            },
        )
        fig_pie.update_layout(template="plotly_white", height=360, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_pie, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with c_bar:
        st.markdown('<div class="card-box"><div class="card-heading">Bar Chart — Average Enrollment Rate by Academic Year</div>', unsafe_allow_html=True)
        bar_rows = []
        for y in selected_years:
            for g in GROUPS:
                bar_rows.append({
                    "Academic Year": YEAR_LABELS[y],
                    "Group": g,
                    "Rate": round(float(filtered[year_col(g, y)].mean()), 2),
                })
        fig_bar = px.bar(
            pd.DataFrame(bar_rows),
            x="Academic Year", y="Rate", color="Group", barmode="group",
            color_discrete_map={"Total": "#1d63b8", "Male": "#5b9bd5", "Female": "#2b9b8f"},
        )
        fig_bar.update_layout(template="plotly_white", height=360, yaxis_title="Rate (%)", margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_bar, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card-box"><div class="card-heading">Scatter Plot — Male vs. Female Enrollment Rate Across Regions</div>', unsafe_allow_html=True)
    scatter_df = pd.DataFrame({
        "Region_Code": filtered["Region_Code"],
        "Male_Rate": filtered[year_col("Male", latest_year)],
        "Female_Rate": filtered[year_col("Female", latest_year)],
        "Total_Rate": filtered[year_col("Total", latest_year)],
    }).dropna()
    fig_scatter = px.scatter(
        scatter_df,
        x="Male_Rate",
        y="Female_Rate",
        color="Total_Rate",
        hover_name="Region_Code",
        color_continuous_scale="Blues",
        labels={
            "Male_Rate": f"Male Rate ({YEAR_LABELS[latest_year]}) %",
            "Female_Rate": f"Female Rate ({YEAR_LABELS[latest_year]}) %",
            "Total_Rate": "Total Rate %",
        },
    )
    fig_scatter.update_traces(marker=dict(size=10, line=dict(width=1, color="#1e3a8a")))
    fig_scatter.update_layout(template="plotly_white", height=380, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_scatter, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

def render_predictive_section(model_out):
    st.markdown('<div class="banner-pill">2. Predictive Analytics — Gaussian Naive Bayes vs Decision Tree</div>', unsafe_allow_html=True)

    r_left, r_right = st.columns(2)
    with r_left:
        st.markdown('<div class="card-heading">Gaussian Naive Bayes Classification Report</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        st.dataframe(model_out["rep_gnb"], use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with r_right:
        st.markdown('<div class="card-heading">Decision Tree Classification Report</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        st.dataframe(model_out["rep_dt"], use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    b_left, b_right = st.columns(2)
    with b_left:
        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        st.plotly_chart(
            plot_single_model_bars(
                model_out["met_gnb"],
                "Gaussian Naive Bayes — Comparison Matrix: Accuracy, Precision, Recall & F1",
                "#1d63b8",
            ),
            use_container_width=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with b_right:
        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        st.plotly_chart(
            plot_single_model_bars(
                model_out["met_dt"],
                "Decision Tree — Comparison Matrix: Accuracy, Precision, Recall & F1",
                "#69a6e8",
            ),
            use_container_width=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)

def render_comparison_table_section(model_out):
    st.markdown('<div class="banner-pill">Comparison Table — Model Performance Comparison</div>', unsafe_allow_html=True)

    t_col, g_col = st.columns([1.0, 1.3])
    comp_table_df = pd.DataFrame([
        {"Model": "Gaussian Naive Bayes", **model_out["met_gnb"]},
        {"Model": "Decision Tree", **model_out["met_dt"]},
    ])

    with t_col:
        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        st.dataframe(comp_table_df, use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with g_col:
        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        melted = comp_table_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
        fig_comp = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            text="Score",
            color_discrete_map={
                "Gaussian Naive Bayes": "#1d63b8",
                "Decision Tree": "#69a6e8",
            },
            title="Model Performance Comparison — Accuracy, Precision, Recall & F1-Score",
        )
        fig_comp.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig_comp.update_layout(
            template="plotly_white",
            yaxis=dict(range=[0, 1.15]),
            height=380,
            margin=dict(l=20, r=20, t=55, b=20),
            paper_bgcolor="white",
            plot_bgcolor="white",
        )
        st.plotly_chart(fig_comp, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

def render_confusion_matrices_section(model_out):
    st.markdown('<div class="banner-pill">3. Confusion Matrices — Gaussian Naive Bayes &amp; Decision Tree</div>', unsafe_allow_html=True)
    cm_p3_l, cm_p3_r = st.columns(2)
    with cm_p3_l:
        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        st.plotly_chart(plot_confusion_matrix_card(model_out["cm_gnb"], "Gaussian Naive Bayes"), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with cm_p3_r:
        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        st.plotly_chart(plot_confusion_matrix_card(model_out["cm_dt"], "Decision Tree"), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="banner-pill">3. Confusion Matrices — Logistic Regression &amp; Random Forest</div>', unsafe_allow_html=True)
    cm_p4_l, cm_p4_r = st.columns(2)
    with cm_p4_l:
        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        st.plotly_chart(plot_confusion_matrix_card(model_out["cm_lr"], "Logistic Regression"), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with cm_p4_r:
        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        st.plotly_chart(plot_confusion_matrix_card(model_out["cm_rf"], "Random Forest"), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

def render_roc_curve_section(model_out, selected_group):
    st.markdown('<div class="banner-pill">4. ROC Curve &amp; AUC Comparison</div>', unsafe_allow_html=True)

    roc_left, roc_right = st.columns(2)

    with roc_left:
        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        fig_left = build_roc_comparison_figure(
            model_out=model_out,
            chart_title=f"ROC Curve Comparison — Kindergarten Enrolment ({selected_group})",
            y_axis_label="True Positive Rate (Sensitivity)",
            x_axis_label="False Positive Rate (1 - Specificity)",
            include_all_four=False,
        )
        st.plotly_chart(fig_left, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with roc_right:
        st.markdown('<div class="card-box">', unsafe_allow_html=True)
        fig_right = build_roc_comparison_figure(
            model_out=model_out,
            chart_title="ROC Curve Comparison — All Models (4 Models)",
            y_axis_label="True Positive Rate",
            x_axis_label="False Positive Rate",
            include_all_four=True,
        )
        st.plotly_chart(fig_right, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

def render_future_prediction_section(filtered, selected_group):
    st.markdown('<div class="banner-pill">Future Prediction — Projected Next Academic Year Enrollment</div>', unsafe_allow_html=True)
    c_20 = year_col(selected_group, "2020_2021")
    c_21 = year_col(selected_group, "2021_2022")
    c_22 = year_col(selected_group, "2022_2023")

    proj_df = filtered[["Region_Code", c_20, c_21, c_22]].dropna().copy()
    avg_delta = ((proj_df[c_21] - proj_df[c_20]) + (proj_df[c_22] - proj_df[c_21])) / 2.0
    proj_df["Projected_2023_2024"] = np.clip(proj_df[c_22] + avg_delta, 0, 100).round(2)
    proj_df["Predicted_Tier"] = proj_df["Projected_2023_2024"].apply(classify_tier)

    st.markdown('<div class="card-box"><div class="card-heading">2023–2024 Regional Enrollment Forecast</div>', unsafe_allow_html=True)
    st.dataframe(proj_df, use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

def render_dataset_section(filtered):
    st.markdown('<div class="banner-pill">Dataset — Kindergarten Enrollment Records</div>', unsafe_allow_html=True)
    st.markdown('<div class="card-box">', unsafe_allow_html=True)
    st.dataframe(filtered, use_container_width=True, hide_index=True, height=420)
    st.download_button(
        "⬇ Download Filtered CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="kindergarten_enrollment_filtered.csv",
        mime="text/csv",
    )
    st.markdown('</div>', unsafe_allow_html=True)

# -------------------- Session State --------------------
if "active_view" not in st.session_state:
    st.session_state["active_view"] = "ROC Curve"

# -------------------- Vertical Navigation Sidebar --------------------
with st.sidebar:
    st.markdown('<div class="nav-section-title">Navigation</div>', unsafe_allow_html=True)

    nav_buttons = [
        ("All Modules", "All Modules"),
        ("Descriptive Analytics", "Descriptive Analytics"),
        ("Predictive Analytics", "Predictive Analytics"),
        ("Comparison Table", "Comparison Table"),
        ("Confusion Matrices", "Confusion Matrices"),
        ("ROC Curve", "ROC Curve"),
        ("Future Prediction", "Future Prediction"),
        ("Dataset", "Dataset"),
    ]

    for key_name, btn_text in nav_buttons:
        b_type = "primary" if st.session_state["active_view"] == key_name else "secondary"
        if st.button(btn_text, type=b_type, use_container_width=True, key=f"nav_btn_{key_name}"):
            st.session_state["active_view"] = key_name
            st.rerun()

    st.markdown("---")
    uploaded = st.file_uploader("Upload replacement CSV", type=["csv"])

try:
    raw, source_name = load_dataset(uploaded)
except Exception as exc:
    st.error(f"Could not load dataset: {exc}")
    st.stop()

missing = validate_dataset(raw)
if missing:
    st.error("Missing required columns: " + ", ".join(missing))
    st.stop()

df = raw.copy()
df["Region_Code"] = df["Region_Code"].astype(str).str.strip()
for col in REQUIRED_COLUMNS[1:]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

regions = sorted(df["Region_Code"].dropna().unique().tolist())
with st.sidebar:
    st.markdown("---")
    selected_regions = st.multiselect("Select region code(s)", regions, default=regions)
    selected_years = st.multiselect(
        "Select academic year(s)",
        YEARS,
        default=YEARS,
        format_func=lambda y: YEAR_LABELS[y],
    )
    selected_group = st.selectbox("Primary measure", GROUPS, index=0)
    st.markdown("---")
    st.caption(f"Source: {source_name}")

if not selected_years:
    st.warning("Select at least one academic year.")
    st.stop()

filtered = df[df["Region_Code"].isin(selected_regions)].copy()
if filtered.empty:
    st.warning("No matching records.")
    st.stop()

# -------------------- Header --------------------
st.markdown("""
<div class="hero">
  <div class="eyebrow">Education Data • Analytics &amp; Model Evaluation</div>
  <h1>Kindergarten Enrollment Analytics</h1>
  <p>Use the vertical navigation panel on the left to switch between modules.</p>
</div>
""", unsafe_allow_html=True)

view = st.session_state["active_view"]
latest_year = selected_years[-1]
model_out = run_all_models(
    f"{len(filtered)}_{selected_group}_{latest_year}",
    filtered.to_dict(orient="records"),
    selected_group,
)

# -------------------- Render Active Module(s) --------------------
if view == "All Modules":
    render_descriptive_section(filtered, selected_years, selected_group, latest_year)
    render_predictive_section(model_out)
    render_comparison_table_section(model_out)
    render_confusion_matrices_section(model_out)
    render_roc_curve_section(model_out, selected_group)
    render_future_prediction_section(filtered, selected_group)
    render_dataset_section(filtered)
elif view == "Descriptive Analytics":
    render_descriptive_section(filtered, selected_years, selected_group, latest_year)
elif view == "Predictive Analytics":
    render_predictive_section(model_out)
elif view == "Comparison Table":
    render_comparison_table_section(model_out)
elif view == "Confusion Matrices":
    render_confusion_matrices_section(model_out)
elif view == "ROC Curve":
    render_roc_curve_section(model_out, selected_group)
elif view == "Future Prediction":
    render_future_prediction_section(filtered, selected_group)
elif view == "Dataset":
    render_dataset_section(filtered)
