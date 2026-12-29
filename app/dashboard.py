
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
from pathlib import Path

# ==========================================================
# PROJECT PATH CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.explain import explain_transaction
from src.predict import predict_transaction

# ==========================================================
# CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="FraudGuard | Risk Intelligence",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# ENTERPRISE DARK THEME
# ==========================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    :root {
        --background: #0b1018;
        --sidebar: #0e1622;
        --panel: #121d2b;
        --panel-light: #172536;
        --border: #253548;
        --text: #e5edf5;
        --muted: #8496aa;
        --blue: #5597df;
        --green: #39b98a;
        --red: #e36d78;
        --amber: #e4ad57;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: var(--background);
        color: var(--text);
    }

    [data-testid="stSidebar"] {
        background: var(--sidebar);
        border-right: 1px solid var(--border);
    }

    [data-testid="stHeader"] {
        background: var(--background);
    }

    h1, h2, h3, h4 {
        color: var(--text) !important;
        font-weight: 600 !important;
        letter-spacing: -0.4px;
    }

    p, label {
        color: #b0bdcc;
    }

    .brand {
        font-size: 21px;
        font-weight: 700;
        color: #eaf2fa;
        letter-spacing: -0.6px;
    }

    .brand-sub {
        color: var(--muted);
        font-size: 11px;
        margin-top: 4px;
        letter-spacing: 1.2px;
        text-transform: uppercase;
    }

    .page-title {
        font-size: 25px;
        font-weight: 600;
        color: var(--text);
        letter-spacing: -0.7px;
    }

    .page-description {
        font-size: 13px;
        color: var(--muted);
        margin-top: 5px;
        margin-bottom: 25px;
    }

    .section-label {
        font-size: 11px;
        color: var(--muted);
        letter-spacing: 1.1px;
        text-transform: uppercase;
        font-weight: 600;
        margin-bottom: 12px;
    }

    .metric-panel {
        background: var(--panel);
        border: 1px solid var(--border);
        border-radius: 9px;
        padding: 17px 19px;
        min-height: 105px;
    }

    .metric-label {
        color: var(--muted);
        font-size: 12px;
        margin-bottom: 12px;
    }

    .metric-value {
        color: var(--text);
        font-size: 25px;
        font-weight: 600;
        letter-spacing: -0.7px;
    }

    .metric-note {
        color: var(--muted);
        font-size: 11px;
        margin-top: 6px;
    }

    .content-panel {
        background: var(--panel);
        border: 1px solid var(--border);
        border-radius: 9px;
        padding: 19px;
    }

    .status-dot {
        color: var(--green);
        font-size: 12px;
        font-weight: 600;
    }

    .stButton > button,
    .stFormSubmitButton > button {
        background: #245d96;
        border: 1px solid #367bb9;
        color: white;
        border-radius: 6px;
        font-weight: 500;
        min-height: 42px;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background: #2c70ae;
        border-color: #5597df;
        color: white;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 8px;
    }

    div[data-testid="stMetric"] {
        background: var(--panel);
        border: 1px solid var(--border);
        padding: 15px;
        border-radius: 8px;
    }

    div[data-testid="stMetricLabel"] {
        color: var(--muted);
    }

    div[data-testid="stMetricValue"] {
        color: var(--text);
    }

    input, textarea {
        background-color: var(--panel) !important;
    }

    hr {
        border-color: var(--border);
    }

    #MainMenu, footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================================
# DATA AND SESSION STATE
# ==========================================================

@st.cache_data
def load_dataset():

    dataset_path = PROJECT_ROOT / "dataset" / "creditcard.csv"

    if dataset_path.exists():
        return pd.read_csv(dataset_path)

    return None


df = load_dataset()


if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "last_row" not in st.session_state:
    st.session_state.last_row = None

if "last_transaction" not in st.session_state:
    st.session_state.last_transaction = None

if "last_explanation" not in st.session_state:
    st.session_state.last_explanation = None


# ==========================================================
# REUSABLE FUNCTIONS
# ==========================================================

def page_header(title, description):

    st.markdown(
        f'<div class="page-title">{title}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="page-description">{description}</div>',
        unsafe_allow_html=True
    )


def metric_card(label, value, note=""):

    st.markdown(f"""
        <div class="metric-panel">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
    """, unsafe_allow_html=True)


def chart_layout(fig, height=330):

    fig.update_layout(
        height=height,
        paper_bgcolor="#121d2b",
        plot_bgcolor="#121d2b",
        font=dict(
            family="Inter",
            color="#b0bdcc",
            size=11
        ),
        margin=dict(l=15, r=15, t=35, b=15),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            y=1.12
        ),
        xaxis=dict(
            gridcolor="#253548",
            zerolinecolor="#253548"
        ),
        yaxis=dict(
            gridcolor="#253548",
            zerolinecolor="#253548"
        )
    )

    return fig


def create_risk_gauge(probability):

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability,
            number={
                "suffix": "%",
                "font": {
                    "size": 37,
                    "color": "#e5edf5"
                }
            },
            title={
                "text": "ESTIMATED FRAUD PROBABILITY",
                "font": {
                    "size": 11,
                    "color": "#8496aa"
                }
            },
            gauge={
                "shape": "angular",
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 0,
                    "tickcolor": "#8496aa",
                    "tickfont": {
                        "color": "#8496aa",
                        "size": 9
                    }
                },
                "bar": {
                    "color": "#5597df",
                    "thickness": 0.22
                },
                "bgcolor": "#172536",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 30], "color": "#183a35"},
                    {"range": [30, 50], "color": "#443b29"},
                    {"range": [50, 100], "color": "#442b32"}
                ]
            }
        )
    )

    fig.update_layout(
        height=270,
        paper_bgcolor="#121d2b",
        font_color="#e5edf5",
        margin=dict(l=25, r=25, t=65, b=5)
    )

    return fig


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.markdown(
        '<div class="brand">FRAUDGUARD</div>'
        '<div class="brand-sub">Risk Intelligence Platform</div>',
        unsafe_allow_html=True
    )

    st.write("")
    st.divider()

    st.markdown(
        '<div class="section-label">WORKSPACE</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Transaction Analysis",
            "Dataset Explorer",
            "Model Performance",
            "Prediction History"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown(
        '<div class="section-label">SYSTEM STATUS</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="status-dot">● Prediction Engine Ready</div>',
        unsafe_allow_html=True
    )

    st.write("")
    st.caption("Model: Random Forest")
    environment = (
        "Streamlit Cloud"
        if st.runtime.exists()
        else "Local Development"
    )
    st.caption(f"Environment: {environment}")
    st.caption("Version: 1.0.0")


# ==========================================================
# OVERVIEW
# ==========================================================

if page == "Overview":

    page_header(
        "Risk Intelligence Overview",
        "AI-powered transaction analysis and fraud detection model monitoring."
    )

    if df is None:

        st.info(
            "Historical dataset is not available in this deployment. "
            "You can still investigate transactions using the prediction model."
        )

    else:

        st.info(
            "Historical dataset statistics are shown below. "
            "These figures do not represent live banking activity."
        )

        total = len(df)
        fraud_count = int(df["Class"].sum())
        genuine_count = total - fraud_count
        fraud_rate = fraud_count / total * 100

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            metric_card(
                "TOTAL RECORDS",
                f"{total:,}",
                "Historical dataset"
            )

        with col2:
            metric_card(
                "FRAUD RECORDS",
                f"{fraud_count:,}",
                "Classified fraud"
            )

        with col3:
            metric_card(
                "GENUINE RECORDS",
                f"{genuine_count:,}",
                "Classified genuine"
            )

        with col4:
            metric_card(
                "FRAUD RATE",
                f"{fraud_rate:.2f}%",
                "Historical proportion"
            )

        st.write("")

        st.markdown(
            '<div class="section-label">DATASET ANALYTICS</div>',
            unsafe_allow_html=True
        )

        left, right = st.columns(2)

        with left:

            st.markdown("#### Transaction Class Distribution")

            distribution = pd.DataFrame({
                "Type": ["Genuine", "Fraud"],
                "Count": [genuine_count, fraud_count]
            })

            fig = px.pie(
                distribution,
                names="Type",
                values="Count",
                hole=0.72,
                color="Type",
                color_discrete_map={
                    "Genuine": "#5597df",
                    "Fraud": "#e36d78"
                }
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent",
                marker=dict(
                    line=dict(
                        color="#121d2b",
                        width=3
                    )
                )
            )

            fig = chart_layout(fig, 340)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            st.markdown("#### Average Transaction Amount")

            amounts = (
                df.groupby("Class")["Amount"]
                .mean()
                .reset_index()
            )

            amounts["Type"] = amounts["Class"].map({
                0: "Genuine",
                1: "Fraud"
            })

            fig = px.bar(
                amounts,
                x="Type",
                y="Amount",
                color="Type",
                color_discrete_map={
                    "Genuine": "#5597df",
                    "Fraud": "#e36d78"
                },
                labels={
                    "Amount": "Average amount"
                }
            )

            fig.update_layout(showlegend=False)

            fig = chart_layout(fig, 340)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.markdown(
        '<div class="section-label">RECENT MODEL ACTIVITY</div>',
        unsafe_allow_html=True
    )

    if st.session_state.history:

        st.dataframe(
            pd.DataFrame(st.session_state.history).tail(5),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.caption("No predictions recorded in this session.")


# ==========================================================
# TRANSACTION ANALYSIS
# ==========================================================

elif page == "Transaction Analysis":

    page_header(
        "Transaction Investigation",
        "Submit transaction features for AI-powered fraud risk assessment."
    )

    left, right = st.columns([1, 1])

    with left:

        st.markdown(
            '<div class="section-label">TRANSACTION INPUT</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="content-panel">',
            unsafe_allow_html=True
        )

        st.markdown("**Enter transaction features**")

        st.caption(
            "Enter Time, V1–V28 and Amount. "
            "V1–V28 are anonymized PCA components."
        )

        features = (
            ["Time"]
            + [f"V{i}" for i in range(1, 29)]
            + ["Amount"]
        )

        with st.form("transaction_form"):

            transaction = {}

            input_columns = st.columns(2)

            for index, feature in enumerate(features):

                with input_columns[index % 2]:

                    default_value = (
                        100.0 if feature == "Amount" else 0.0
                    )

                    transaction[feature] = st.number_input(
                        feature,
                        value=default_value,
                        format="%.6f",
                        key=f"input_{feature}"
                    )

            analyze = st.form_submit_button(
                "Run Fraud Assessment",
                use_container_width=True
            )

        st.markdown('</div>', unsafe_allow_html=True)

        if analyze:

            try:

                with st.spinner("Evaluating transaction features..."):

                    result = predict_transaction(transaction)

                st.session_state.last_result = result

                st.session_state.last_row = "Manual transaction"

                st.session_state.last_transaction = transaction

                st.session_state.last_explanation = None

                st.session_state.history.append({
                    "Record": "Manual",
                    "Amount": round(
                        float(transaction["Amount"]),
                        2
                    ),
                    "Probability": result["fraud_probability"],
                    "Prediction": result["prediction"],
                    "Risk": result["risk_level"]
                })

                st.success("Assessment completed.")

            except Exception as error:

                st.error(f"Prediction failed: {error}")

    # ------------------------------------------------------
    # ASSESSMENT RESULT
    # ------------------------------------------------------

    with right:

        st.markdown(
            '<div class="section-label">ASSESSMENT RESULT</div>',
            unsafe_allow_html=True
        )

        result = st.session_state.last_result

        if result is not None:

            probability = float(
                result["fraud_probability"]
            )

            st.plotly_chart(
                create_risk_gauge(probability),
                use_container_width=True
            )

            st.markdown(
                '<div class="content-panel">',
                unsafe_allow_html=True
            )

            st.markdown("**MODEL CLASSIFICATION**")

            if result["prediction"] == "Fraudulent":

                st.markdown(
                    '<span style="color:#e36d78;font-size:22px;'
                    'font-weight:600;">Fraudulent</span>',
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    '<span style="color:#39b98a;font-size:22px;'
                    'font-weight:600;">Legitimate</span>',
                    unsafe_allow_html=True
                )

            st.write("")

            st.write(
                f"Risk level: **{result['risk_level']}**"
            )

            st.write(
                f"Analyzed transaction: **{st.session_state.last_row}**"
            )

            st.markdown('</div>', unsafe_allow_html=True)

            st.caption(
                "Model probability is an estimate based on learned patterns. "
                "It is not a guarantee of fraudulent activity."
            )

            st.write("")

            st.markdown(
                '<div class="section-label">EXPLAINABLE AI ANALYSIS</div>',
                unsafe_allow_html=True
            )

            if st.button(
                "Explain Prediction with SHAP",
                use_container_width=True
            ):

                try:

                    with st.spinner(
                        "Analyzing feature contributions..."
                    ):

                        explanation = explain_transaction(
                            st.session_state.last_transaction
                        )

                        st.session_state.last_explanation = explanation

                except Exception as error:

                    st.error(
                        f"SHAP explanation failed: {error}"
                    )

            explanation = st.session_state.last_explanation

            if explanation is not None:

                st.markdown("#### Top Influencing Features")

                fig = px.bar(
                    explanation.sort_values("SHAP Value"),
                    x="SHAP Value",
                    y="Feature",
                    color="Impact",
                    orientation="h",
                    color_discrete_map={
                        "Increases fraud risk": "#e36d78",
                        "Decreases fraud risk": "#39b98a"
                    },
                    labels={
                        "SHAP Value": "Contribution to fraud probability",
                        "Feature": "Transaction feature"
                    }
                )

                fig.add_vline(
                    x=0,
                    line_dash="dash",
                    line_color="#8496aa"
                )

                fig = chart_layout(fig, 400)

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.caption(
                    "Positive contributions push the model towards fraud; "
                    "negative contributions push the model towards legitimate. "
                    "V1–V28 are anonymized PCA components."
                )

        else:

            st.markdown(
                '<div class="content-panel">'
                '<p style="color:#8496aa;">'
                'No assessment available. Enter transaction features '
                'and run the fraud assessment to view results.'
                '</p></div>',
                unsafe_allow_html=True
            )


# ==========================================================
# DATASET EXPLORER
# ==========================================================

elif page == "Dataset Explorer":

    page_header(
        "Historical Dataset Explorer",
        "Filter and inspect the anonymized transaction dataset."
    )

    if df is None:

        st.info(
            "The historical CSV dataset is not included in this deployment. "
            "Transaction prediction remains available under Transaction Analysis."
        )

    else:

        col1, col2 = st.columns(2)

        with col1:

            amount_range = st.slider(
                "Transaction amount range",
                min_value=float(df["Amount"].min()),
                max_value=float(df["Amount"].max()),
                value=(
                    float(df["Amount"].min()),
                    float(df["Amount"].max())
                )
            )

        with col2:

            class_filter = st.selectbox(
                "Transaction classification",
                ["All", "Genuine", "Fraud"]
            )

        filtered = df[
            (df["Amount"] >= amount_range[0]) &
            (df["Amount"] <= amount_range[1])
        ]

        if class_filter == "Genuine":

            filtered = filtered[
                filtered["Class"] == 0
            ]

        elif class_filter == "Fraud":

            filtered = filtered[
                filtered["Class"] == 1
            ]

        st.metric(
            "Matching records",
            f"{len(filtered):,}"
        )

        st.dataframe(
            filtered.head(100),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Displaying a maximum of 100 records."
        )


# ==========================================================
# MODEL PERFORMANCE
# ==========================================================

elif page == "Model Performance":

    page_header(
        "Model Evaluation",
        "Compare classification models using metrics designed for imbalanced fraud detection."
    )

    st.markdown(
        '<div class="section-label">MODEL COMPARISON</div>',
        unsafe_allow_html=True
    )

    comparison = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC",
            "PR-AUC"
        ],
        "Logistic Regression": [
            97.42, 5.80, 91.84, 10.92, 96.99, 72.49
        ],
        "Random Forest": [
            99.89, 64.34, 84.69, 73.13, 98.47, 83.20
        ]
    })

    st.dataframe(
        comparison.set_index("Metric").style.format("{:.2f}%"),
        use_container_width=True
    )

    st.markdown("#### Performance Comparison")

    comparison_long = comparison.melt(
        id_vars="Metric",
        var_name="Model",
        value_name="Score"
    )

    fig = px.bar(
        comparison_long,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        text_auto=".2f",
        color_discrete_map={
            "Logistic Regression": "#5597df",
            "Random Forest": "#39b98a"
        },
        labels={
            "Score": "Score (%)"
        }
    )

    fig.update_traces(
        textposition="outside"
    )

    fig.update_yaxes(
        range=[0, 110]
    )

    fig = chart_layout(fig, 420)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    st.markdown(
        '<div class="section-label">SELECTED MODEL</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Random Forest Classifier")

    st.write(
        "Random Forest was selected for the prediction pipeline "
        "because it achieved a stronger balance between precision, "
        "recall and overall fraud detection performance."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        metric_card(
            "PRECISION",
            "64.34%",
            "83 true fraud predictions out of 129 alerts"
        )

    with col2:

        metric_card(
            "RECALL",
            "84.69%",
            "83 of 98 fraud cases detected"
        )

    with col3:

        metric_card(
            "PR-AUC",
            "83.20%",
            "Precision-recall performance"
        )

    st.divider()

    st.markdown(
        '<div class="section-label">RANDOM FOREST CONFUSION MATRIX</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns([1.15, 1])

    with left:

        matrix = [
            [56818, 46],
            [15, 83]
        ]

        fig = go.Figure(
            data=go.Heatmap(
                z=matrix,
                x=[
                    "Predicted Genuine",
                    "Predicted Fraud"
                ],
                y=[
                    "Actual Genuine",
                    "Actual Fraud"
                ],
                text=matrix,
                texttemplate="%{text:,}",
                colorscale=[
                    [0, "#162a40"],
                    [1, "#347ab4"]
                ],
                showscale=False,
                xgap=3,
                ygap=3
            )
        )

        fig.update_layout(
            height=330,
            paper_bgcolor="#121d2b",
            plot_bgcolor="#121d2b",
            font_color="#e5edf5",
            margin=dict(
                l=15,
                r=15,
                t=30,
                b=15
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.markdown("#### Classification Summary")

        metric_card(
            "TRUE NEGATIVES",
            "56,818",
            "Genuine correctly classified"
        )

        st.write("")

        metric_card(
            "TRUE POSITIVES",
            "83",
            "Fraud correctly detected"
        )

        st.write("")

        metric_card(
            "FALSE POSITIVES",
            "46",
            "Genuine flagged as fraud"
        )

        st.write("")

        metric_card(
            "FALSE NEGATIVES",
            "15",
            "Fraud cases missed"
        )

    st.warning(
        "Both models were evaluated on the same held-out test split. "
        "The Random Forest currently uses a 0.5 classification threshold. "
        "The final model choice depends on the relative cost of false "
        "alerts and missed fraud."
    )


# ==========================================================
# PREDICTION HISTORY
# ==========================================================

elif page == "Prediction History":

    page_header(
        "Prediction Audit Trail",
        "Review transaction assessments performed during this dashboard session."
    )

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.metric(
            "Total assessments this session",
            len(history_df)
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.write("")

        if st.button("Clear Session History"):

            st.session_state.history = []
            st.session_state.last_result = None
            st.session_state.last_row = None
            st.session_state.last_transaction = None
            st.session_state.last_explanation = None

            st.rerun()

    else:

        st.info(
            "No transaction assessments have been recorded yet."
        )


# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.caption(
    "FRAUDGUARD | Financial Transaction Risk Intelligence | "
    "Python · Scikit-learn · FastAPI · Streamlit · SHAP"
)
