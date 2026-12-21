"""CreditWise — Loan Approval Prediction Streamlit Application."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from train_model import (
    BASE_NUMERIC_COLS,
    DATA_PATH,
    TARGET_COL,
    load_dataset,
    prepare_features,
    train_all_models,
)

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CreditWise | Loan Approval System",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-title {
            font-size: 2.15rem;
            font-weight: 800;
            color: #0F172A;
            margin-bottom: 0.2rem;
            letter-spacing: -0.02em;
        }
        .main-subtitle {
            font-size: 1.02rem;
            color: #475569;
            margin-bottom: 1.2rem;
        }
        .decision-card {
            padding: 1.35rem 1.6rem;
            border-radius: 14px;
            margin-bottom: 1rem;
            border: 1px solid transparent;
        }
        .decision-approved {
            background: #ECFDF5;
            border-color: #10B981;
            color: #065F46;
        }
        .decision-rejected {
            background: #FEF2F2;
            border-color: #EF4444;
            color: #991B1B;
        }
        .decision-heading {
            font-size: 1.55rem;
            font-weight: 800;
            margin: 0 0 0.25rem 0;
        }
        .decision-sub {
            font-size: 0.98rem;
            margin: 0;
            opacity: 0.92;
        }
        .kpi-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.9rem 1.1rem;
            text-align: left;
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .kpi-value {
            font-size: 1.45rem;
            font-weight: 800;
            color: #0F172A;
            margin-top: 0.15rem;
        }
        .factor-chip {
            padding: 0.55rem 0.85rem;
            border-radius: 10px;
            margin-bottom: 0.45rem;
            font-size: 0.92rem;
            border: 1px solid #E2E8F0;
            background: #F8FAFC;
            color: #0F172A;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Training CreditWise ML models...")
def get_artifacts() -> dict:
    """Train and cache all model pipelines in memory for the current environment."""
    return train_all_models(DATA_PATH)


@st.cache_data(show_spinner=False)
def get_raw_data() -> pd.DataFrame:
    """Load and cache the raw CSV dataset for exploratory charts."""
    return load_dataset(DATA_PATH)


PRESETS: dict[str, dict] = {
    "Typical Applicant (Dataset Median)": {
        "Applicant_Income": 10548,
        "Coapplicant_Income": 5205,
        "Age": 40,
        "Dependents": 1,
        "Credit_Score": 678,
        "Existing_Loans": 2,
        "DTI_Ratio": 0.34,
        "Savings": 9880,
        "Collateral_Value": 24321,
        "Loan_Amount": 21210,
        "Loan_Term": 48,
        "Education_Level": "Graduate",
        "Employment_Status": "Salaried",
        "Marital_Status": "Married",
        "Loan_Purpose": "Business",
        "Property_Area": "Urban",
        "Gender": "Male",
        "Employer_Category": "Private",
    },
    "Strong Profile (High Credit, Low DTI)": {
        "Applicant_Income": 17500,
        "Coapplicant_Income": 7200,
        "Age": 36,
        "Dependents": 1,
        "Credit_Score": 775,
        "Existing_Loans": 0,
        "DTI_Ratio": 0.16,
        "Savings": 18200,
        "Collateral_Value": 44000,
        "Loan_Amount": 12000,
        "Loan_Term": 36,
        "Education_Level": "Graduate",
        "Employment_Status": "Salaried",
        "Marital_Status": "Married",
        "Loan_Purpose": "Home",
        "Property_Area": "Urban",
        "Gender": "Female",
        "Employer_Category": "MNC",
    },
    "High-Risk Profile (Low Credit, High DTI)": {
        "Applicant_Income": 4200,
        "Coapplicant_Income": 500,
        "Age": 27,
        "Dependents": 3,
        "Credit_Score": 575,
        "Existing_Loans": 4,
        "DTI_Ratio": 0.56,
        "Savings": 1200,
        "Collateral_Value": 5000,
        "Loan_Amount": 34000,
        "Loan_Term": 84,
        "Education_Level": "Not Graduate",
        "Employment_Status": "Unemployed",
        "Marital_Status": "Single",
        "Loan_Purpose": "Personal",
        "Property_Area": "Rural",
        "Gender": "Male",
        "Employer_Category": "Unemployed",
    },
}


def render_kpi_card(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_profile_notes(applicant: dict, stats: dict) -> list[tuple[str, str]]:
    """Generate concise, dataset-grounded observations for the submitted applicant."""
    ns = stats["numeric_stats"]
    notes: list[tuple[str, str]] = []

    if applicant["Credit_Score"] >= ns["Credit_Score"]["median"]:
        notes.append(
            (
                "Strong",
                f"Credit Score ({applicant['Credit_Score']}) is at or above the dataset "
                f"median ({ns['Credit_Score']['median']:.0f}).",
            )
        )
    else:
        notes.append(
            (
                "Watch",
                f"Credit Score ({applicant['Credit_Score']}) is below the dataset "
                f"median ({ns['Credit_Score']['median']:.0f}).",
            )
        )

    if applicant["DTI_Ratio"] <= ns["DTI_Ratio"]["median"]:
        notes.append(
            (
                "Strong",
                f"DTI Ratio ({applicant['DTI_Ratio']:.2f}) is at or below the dataset "
                f"median ({ns['DTI_Ratio']['median']:.2f}).",
            )
        )
    else:
        notes.append(
            (
                "Watch",
                f"DTI Ratio ({applicant['DTI_Ratio']:.2f}) is above the dataset "
                f"median ({ns['DTI_Ratio']['median']:.2f}), increasing repayment pressure.",
            )
        )

    if applicant["Collateral_Value"] >= applicant["Loan_Amount"]:
        notes.append(
            (
                "Strong",
                f"Collateral ({applicant['Collateral_Value']:,.0f}) fully covers the "
                f"requested loan ({applicant['Loan_Amount']:,.0f}).",
            )
        )
    else:
        coverage = (
            (applicant["Collateral_Value"] / applicant["Loan_Amount"]) * 100
            if applicant["Loan_Amount"] > 0
            else 0.0
        )
        notes.append(
            (
                "Watch",
                f"Collateral covers {coverage:.0f}% of the requested loan amount.",
            )
        )

    total_income = applicant["Applicant_Income"] + applicant["Coapplicant_Income"]
    if total_income >= ns["Applicant_Income"]["median"] + ns["Coapplicant_Income"]["median"]:
        notes.append(
            (
                "Strong",
                f"Combined income ({total_income:,.0f}) is above the combined dataset median.",
            )
        )
    else:
        notes.append(
            (
                "Info",
                f"Combined income is {total_income:,.0f} (Savings: {applicant['Savings']:,.0f}).",
            )
        )

    return notes


# ---------------------------------------------------------------------------
# Load Artifacts
# ---------------------------------------------------------------------------
artifacts = get_artifacts()
models: dict = artifacts["models"]
metrics: dict = artifacts["metrics"]
stats: dict = artifacts["stats"]
correlations: pd.Series = artifacts["correlations"]
raw_df = get_raw_data()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 💳 CreditWise Controls")
    model_names = list(models.keys())
    selected_model_name = st.selectbox(
        "Active Prediction Model",
        options=model_names,
        index=model_names.index("Logistic Regression"),
        help="Switch between all four trained classifiers to compare predictions and metrics.",
    )

    sel_metrics = metrics[selected_model_name]
    st.caption(sel_metrics["description"])

    st.markdown("#### Test Set Metrics")
    c1, c2 = st.columns(2)
    c1.metric("Precision", f"{sel_metrics['precision']:.3f}")
    c2.metric("Recall", f"{sel_metrics['recall']:.3f}")
    c3, c4 = st.columns(2)
    c3.metric("F1 Score", f"{sel_metrics['f1']:.3f}")
    c4.metric("Accuracy", f"{sel_metrics['accuracy']:.3f}")

    st.divider()
    st.markdown("#### Dataset Split")
    st.write(
        f"- **Total rows:** {stats['total_rows']}\n"
        f"- **Labeled rows used:** {stats['labeled_rows']} "
        f"({stats['missing_target_rows']} unlabeled dropped)\n"
        f"- **Train / Test:** {artifacts['train_size']} / {artifacts['test_size']} (stratified 80/20)"
    )
    st.divider()
    st.caption(
        "Built for educational & portfolio demonstration purposes using "
        "`Data/loan_approval_data.csv`. Predictions are not financial advice."
    )

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<div class="main-title">💳 CreditWise Loan Approval System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="main-subtitle">'
    "Interactive machine learning app for predicting loan approval likelihood, "
    "comparing classifier performance, and exploring applicant data insights."
    "</div>",
    unsafe_allow_html=True,
)

tab_predict, tab_models, tab_eda = st.tabs(
    ["🔮 Predict Approval", "📊 Model Performance", "📈 Dataset & EDA"]
)

def apply_preset() -> None:
    """Copy the selected preset values into widget session state."""
    selected = st.session_state["preset_choice"]
    for field, val in PRESETS[selected].items():
        st.session_state[f"inp_{field}"] = val


# Initialize form widget defaults once
_default_preset = list(PRESETS.keys())[0]
if "preset_choice" not in st.session_state:
    st.session_state["preset_choice"] = _default_preset
for _field, _val in PRESETS[_default_preset].items():
    st.session_state.setdefault(f"inp_{_field}", _val)

# ---------------------------------------------------------------------------
# TAB 1: Prediction Interface
# ---------------------------------------------------------------------------
with tab_predict:
    st.selectbox(
        "Load a sample applicant preset (optional)",
        options=list(PRESETS.keys()),
        key="preset_choice",
        on_change=apply_preset,
        help="Quickly test how the model responds to different applicant profiles.",
    )
    cat_opts = stats["category_options"]

    with st.form("loan_application_form"):
        col_personal, col_finance, col_loan = st.columns(3, gap="large")

        with col_personal:
            st.markdown("##### Personal & Employment")
            age = st.number_input("Age", min_value=18, max_value=80, key="inp_Age")
            gender = st.selectbox("Gender", options=cat_opts["Gender"], key="inp_Gender")
            marital_status = st.selectbox(
                "Marital Status",
                options=cat_opts["Marital_Status"],
                key="inp_Marital_Status",
            )
            dependents = st.number_input(
                "Dependents",
                min_value=0,
                max_value=10,
                key="inp_Dependents",
            )
            education = st.selectbox(
                "Education Level",
                options=cat_opts["Education_Level"],
                key="inp_Education_Level",
            )
            employment_status = st.selectbox(
                "Employment Status",
                options=cat_opts["Employment_Status"],
                key="inp_Employment_Status",
            )
            employer_category = st.selectbox(
                "Employer Category",
                options=cat_opts["Employer_Category"],
                key="inp_Employer_Category",
            )

        with col_finance:
            st.markdown("##### Income & Credit Profile")
            applicant_income = st.number_input(
                "Applicant Income",
                min_value=0,
                max_value=100000,
                step=500,
                key="inp_Applicant_Income",
            )
            coapplicant_income = st.number_input(
                "Coapplicant Income",
                min_value=0,
                max_value=100000,
                step=500,
                key="inp_Coapplicant_Income",
            )
            credit_score = st.slider(
                "Credit Score",
                min_value=550,
                max_value=800,
                key="inp_Credit_Score",
                help="Dataset range: 550 – 799 (strongest positive predictor).",
            )
            dti_ratio = st.slider(
                "Debt-to-Income (DTI) Ratio",
                min_value=0.10,
                max_value=0.60,
                step=0.01,
                key="inp_DTI_Ratio",
                help="Dataset range: 0.10 – 0.60 (strongest negative predictor).",
            )
            existing_loans = st.number_input(
                "Existing Loans",
                min_value=0,
                max_value=10,
                key="inp_Existing_Loans",
            )
            savings = st.number_input(
                "Savings",
                min_value=0,
                max_value=100000,
                step=500,
                key="inp_Savings",
            )

        with col_loan:
            st.markdown("##### Loan Request Details")
            loan_amount = st.number_input(
                "Loan Amount",
                min_value=500,
                max_value=100000,
                step=500,
                key="inp_Loan_Amount",
            )
            loan_term_options = [12, 24, 36, 48, 60, 72, 84]
            loan_term = st.selectbox(
                "Loan Term (months)",
                options=loan_term_options,
                key="inp_Loan_Term",
            )
            loan_purpose = st.selectbox(
                "Loan Purpose",
                options=cat_opts["Loan_Purpose"],
                key="inp_Loan_Purpose",
            )
            property_area = st.selectbox(
                "Property Area",
                options=cat_opts["Property_Area"],
                key="inp_Property_Area",
            )
            collateral_value = st.number_input(
                "Collateral Value",
                min_value=0,
                max_value=200000,
                step=1000,
                key="inp_Collateral_Value",
            )

        submitted = st.form_submit_button(
            "Evaluate Loan Application",
            type="primary",
            width="stretch",
        )

    if submitted:
        applicant = {
            "Applicant_Income": float(applicant_income),
            "Coapplicant_Income": float(coapplicant_income),
            "Age": float(age),
            "Dependents": float(dependents),
            "Credit_Score": float(credit_score),
            "Existing_Loans": float(existing_loans),
            "DTI_Ratio": float(dti_ratio),
            "Savings": float(savings),
            "Collateral_Value": float(collateral_value),
            "Loan_Amount": float(loan_amount),
            "Loan_Term": float(loan_term),
            "Education_Level": education,
            "Employment_Status": employment_status,
            "Marital_Status": marital_status,
            "Loan_Purpose": loan_purpose,
            "Property_Area": property_area,
            "Gender": gender,
            "Employer_Category": employer_category,
        }
        input_df = pd.DataFrame([applicant])

        active_pipeline = models[selected_model_name]
        active_engineered = bool(metrics[selected_model_name]["engineered"])
        X_active = prepare_features(input_df, engineered=active_engineered)
        pred_label = int(active_pipeline.predict(X_active)[0])
        proba = active_pipeline.predict_proba(X_active)[0]
        approval_prob = float(proba[1])
        reject_prob = float(proba[0])

        st.divider()
        res_left, res_right = st.columns([1.35, 1], gap="large")

        with res_left:
            if pred_label == 1:
                st.markdown(
                    f"""
                    <div class="decision-card decision-approved">
                        <div class="decision-heading">✅ Likely Approved</div>
                        <p class="decision-sub">
                            <strong>{selected_model_name}</strong> estimates a
                            <strong>{approval_prob * 100:.1f}%</strong> probability of approval.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="decision-card decision-rejected">
                        <div class="decision-heading">❌ Likely Not Approved</div>
                        <p class="decision-sub">
                            <strong>{selected_model_name}</strong> estimates a
                            <strong>{reject_prob * 100:.1f}%</strong> probability of rejection
                            ({approval_prob * 100:.1f}% approval likelihood).
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.caption(f"Approval Probability: **{approval_prob * 100:.1f}%**")
            st.progress(approval_prob)

            st.markdown("##### Key Profile Checks (vs. Dataset)")
            for tag, text in build_profile_notes(applicant, stats):
                icon = "🟢" if tag == "Strong" else ("🟠" if tag == "Watch" else "🔵")
                st.markdown(
                    f'<div class="factor-chip">{icon} <strong>{tag}:</strong> {text}</div>',
                    unsafe_allow_html=True,
                )

        with res_right:
            st.markdown("##### All-Model Consensus")
            consensus_rows = []
            for m_name, pipe in models.items():
                eng = bool(metrics[m_name]["engineered"])
                X_m = prepare_features(input_df, engineered=eng)
                m_pred = int(pipe.predict(X_m)[0])
                m_prob = float(pipe.predict_proba(X_m)[0][1])
                consensus_rows.append(
                    {
                        "Model": m_name,
                        "Prediction": "Approved ✅" if m_pred == 1 else "Not Approved ❌",
                        "Approval Prob.": f"{m_prob * 100:.1f}%",
                    }
                )
            st.dataframe(
                pd.DataFrame(consensus_rows),
                hide_index=True,
                width="stretch",
            )

            total_income = applicant_income + coapplicant_income
            lti = loan_amount / total_income if total_income > 0 else float("inf")
            m1, m2 = st.columns(2)
            m1.metric("Combined Income", f"{total_income:,.0f}")
            m2.metric("Loan / Income", f"{lti:.2f}x" if np.isfinite(lti) else "N/A")

# ---------------------------------------------------------------------------
# TAB 2: Model Performance & Comparison
# ---------------------------------------------------------------------------
with tab_models:
    st.markdown("#### Classifier Comparison (Stratified 80/20 Test Set)")
    comp_rows = []
    for m_name, m in metrics.items():
        comp_rows.append(
            {
                "Model": m_name,
                "Precision": round(m["precision"], 3),
                "Recall": round(m["recall"], 3),
                "F1 Score": round(m["f1"], 3),
                "Accuracy": round(m["accuracy"], 3),
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    st.dataframe(
        comp_df.style.highlight_max(
            subset=["Precision", "Recall", "F1 Score", "Accuracy"],
            color="#D1FAE5",
        ),
        hide_index=True,
        width="stretch",
    )

    chart_col, cm_col = st.columns([1.4, 1], gap="large")

    with chart_col:
        st.markdown("##### Metric Comparison Chart")
        melted = comp_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
        fig_bar, ax_bar = plt.subplots(figsize=(7.5, 4.4))
        sns.barplot(
            data=melted,
            x="Metric",
            y="Score",
            hue="Model",
            palette="viridis",
            ax=ax_bar,
        )
        ax_bar.set_ylim(0, 1.05)
        ax_bar.set_ylabel("Score")
        ax_bar.set_xlabel("")
        ax_bar.legend(loc="lower right", fontsize=8, frameon=True)
        ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
        sns.despine(ax=ax_bar)
        fig_bar.tight_layout()
        st.pyplot(fig_bar)
        plt.close(fig_bar)

    with cm_col:
        st.markdown(f"##### Confusion Matrix — {selected_model_name}")
        cm = np.array(metrics[selected_model_name]["confusion_matrix"])
        fig_cm, ax_cm = plt.subplots(figsize=(4.6, 4.1))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="YlGnBu",
            cbar=False,
            xticklabels=["Pred: No", "Pred: Yes"],
            yticklabels=["Actual: No", "Actual: Yes"],
            annot_kws={"size": 14, "weight": "bold"},
            ax=ax_cm,
        )
        ax_cm.set_title("Test Set Predictions", fontsize=11, pad=10)
        fig_cm.tight_layout()
        st.pyplot(fig_cm)
        plt.close(fig_cm)

        tn, fp, fn, tp = cm.ravel()
        st.caption(
            f"**TN:** {tn} · **FP:** {fp} (false approvals) · "
            f"**FN:** {fn} (missed approvals) · **TP:** {tp}"
        )

# ---------------------------------------------------------------------------
# TAB 3: Dataset & EDA Insights
# ---------------------------------------------------------------------------
with tab_eda:
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Records", f"{stats['total_rows']:,}")
    with k2:
        render_kpi_card("Input Features", f"{stats['total_features']}")
    with k3:
        render_kpi_card("Approval Rate", f"{stats['approval_rate'] * 100:.1f}%")
    with k4:
        render_kpi_card(
            "Median Credit Score",
            f"{stats['numeric_stats']['Credit_Score']['median']:.0f}",
        )

    st.write("")
    eda_left, eda_right = st.columns(2, gap="large")

    with eda_left:
        st.markdown("##### Target Class Distribution (Labeled Rows)")
        counts = stats["approval_counts"]
        labels = ["No (Rejected)", "Yes (Approved)"]
        values = [counts.get("No", 0), counts.get("Yes", 0)]
        fig_pie, ax_pie = plt.subplots(figsize=(5.2, 3.8))
        ax_pie.pie(
            values,
            labels=labels,
            autopct="%1.1f%%",
            startangle=90,
            colors=["#CBD5E1", "#0F766E"],
            wedgeprops={"edgecolor": "white", "linewidth": 2},
        )
        ax_pie.axis("equal")
        fig_pie.tight_layout()
        st.pyplot(fig_pie)
        plt.close(fig_pie)

    with eda_right:
        st.markdown("##### Top Feature Correlations with Loan Approval")
        top_pos = correlations.head(6)
        top_neg = correlations.tail(6)
        top_corr = pd.concat([top_pos, top_neg]).sort_values()
        colors = ["#EF4444" if v < 0 else "#0F766E" for v in top_corr.values]
        fig_corr, ax_corr = plt.subplots(figsize=(6.2, 3.8))
        ax_corr.barh(top_corr.index, top_corr.values, color=colors)
        ax_corr.axvline(0, color="#334155", linewidth=0.9)
        ax_corr.set_xlabel("Pearson Correlation")
        ax_corr.grid(axis="x", linestyle="--", alpha=0.35)
        sns.despine(ax=ax_corr)
        fig_corr.tight_layout()
        st.pyplot(fig_corr)
        plt.close(fig_corr)

    st.divider()
    st.markdown("##### Explore Feature Distribution by Loan Outcome")
    selected_feature = st.selectbox(
        "Select a numeric feature",
        options=BASE_NUMERIC_COLS,
        index=BASE_NUMERIC_COLS.index("Credit_Score"),
    )
    plot_df = raw_df.dropna(subset=[selected_feature, TARGET_COL]).copy()
    fig_dist, (ax_h, ax_b) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    sns.histplot(
        data=plot_df,
        x=selected_feature,
        hue=TARGET_COL,
        bins=22,
        multiple="dodge",
        palette={"No": "#94A3B8", "Yes": "#0F766E"},
        ax=ax_h,
    )
    ax_h.set_title(f"{selected_feature} Histogram")
    sns.despine(ax=ax_h)

    sns.boxplot(
        data=plot_df,
        x=TARGET_COL,
        y=selected_feature,
        hue=TARGET_COL,
        legend=False,
        palette={"No": "#CBD5E1", "Yes": "#5EEAD4"},
        ax=ax_b,
    )
    ax_b.set_title(f"{selected_feature} vs. Loan Approval")
    sns.despine(ax=ax_b)
    fig_dist.tight_layout()
    st.pyplot(fig_dist)
    plt.close(fig_dist)

    with st.expander("Preview Raw Dataset (first 50 rows)"):
        st.dataframe(raw_df.head(50), width="stretch")
