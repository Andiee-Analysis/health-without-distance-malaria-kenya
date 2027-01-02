"""
Health Without Distance — Phase A research demonstrator, design v5.

Run from the project root:
    python -m streamlit run app/app.py

The app loads the exported model via src.predict and does not read raw KIMS/DHS data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import predict_from_inputs  # noqa: E402


AGE_GROUPS = ["Under 5 years", "5–9 years", "10–14 years"]
SEX_OPTIONS = ["Female", "Male"]
RESIDENCE_OPTIONS = ["Urban", "Rural"]
ZONE_OPTIONS = [
    "Highland epidemic prone",
    "Lake endemic",
    "Coast endemic",
    "Seasonal",
    "Low risk",
]

st.set_page_config(
    page_title="Health Without Distance",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --forest: #183D35;
        --forest-deep: #102C27;
        --cream: #F7F4EC;
        --paper: #FFFEFA;
        --terracotta: #B9684D;
        --gold: #D7B56D;
        --ink: #26332F;
        --muted: #68756F;
        --line: #E5E1D7;
    }
    .stApp { background: var(--cream); color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(247,244,236,.94); }
    [data-testid="stSidebar"] { background: var(--forest-deep); }
    [data-testid="stSidebar"] * { color: #F7F4EC; }
    .block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem; }

    .hwd-hero {
        position: relative; overflow: hidden;
        background: linear-gradient(118deg, #183D35 0%, #204B40 68%, #285748 100%);
        color: #FFFEFA; padding: 2.5rem 2.7rem; border-radius: 24px;
        margin: .2rem 0 1.8rem 0;
        box-shadow: 0 18px 45px rgba(24,61,53,.12);
    }
    .hwd-hero-grid {
        display: grid; grid-template-columns: minmax(0,1.35fr) minmax(190px,.65fr);
        align-items: center; gap: 1rem; position: relative; z-index: 1;
    }
    .hwd-hero-kicker {
        color: #E2C98F; font-size: .76rem; font-weight: 800;
        letter-spacing: .16em; text-transform: uppercase; margin-bottom: .9rem;
    }
    .hwd-hero h1 {
        color: #FFFEFA; font-size: clamp(2.1rem,4vw,3.3rem);
        line-height: 1.08; letter-spacing: -.035em; margin: 0 0 .85rem 0;
        font-weight: 750;
    }
    .hwd-hero p { color: #E5EAE5; font-size: 1.02rem; max-width: 720px; line-height: 1.65; }
    .hwd-hero-art { width: 100%; max-width: 270px; justify-self: end; }
    .hwd-hero-art svg { width: 100%; height: auto; display: block; }
    .hwd-pill-row { display:flex; flex-wrap:wrap; gap:.5rem; margin-top:1.15rem; }
    .hwd-pill {
        border:1px solid rgba(247,244,236,.28); color:#F7F4EC;
        background:rgba(247,244,236,.08); border-radius:999px;
        padding:.38rem .75rem; font-size:.75rem;
    }
    .hwd-pill.gold { color:#F1D99D; border-color:rgba(215,181,109,.55); }
    .hwd-kicker {
        color:var(--terracotta); font-size:.75rem; font-weight:800;
        letter-spacing:.15em; text-transform:uppercase; margin:.2rem 0 .55rem;
    }
    .hwd-card {
        background:var(--paper); border:1px solid var(--line); border-radius:18px;
        padding:1.35rem 1.45rem; margin-bottom:1rem;
        box-shadow:0 8px 26px rgba(38,51,47,.035);
    }
    .hwd-card h3 { color:var(--forest); margin:0 0 .45rem; font-size:1.15rem; }
    .hwd-muted { color:var(--muted); font-size:.92rem; line-height:1.6; }
    .hwd-notice {
        background:#F2E8D8; border:1px solid #E8D8BD; color:#57452E;
        border-radius:14px; padding:1rem 1.2rem; line-height:1.55;
        font-size:.9rem; margin:1rem 0 1.3rem;
    }
    .hwd-result {
        background:#EDF2EC; border:1px solid #D7E2D7; border-left:5px solid var(--terracotta);
        border-radius:16px; padding:1.4rem 1.5rem; margin:.8rem 0 1rem;
        box-shadow:0 10px 28px rgba(24,61,53,.06);
    }
    .hwd-result-label { color:var(--forest); font-size:.78rem; font-weight:800; letter-spacing:.1em; text-transform:uppercase; }
    .hwd-result-value { color:var(--forest); font-size:clamp(2.5rem,5vw,3.5rem); line-height:1.15; font-weight:750; letter-spacing:-.04em; margin:.3rem 0; }
    .hwd-footer { border-top:1px solid var(--line); color:var(--muted); padding-top:1.2rem; margin-top:2.5rem; font-size:.82rem; }

    .hwd-table-wrap {
        background: #FFFEFA;
        border: 1px solid #E5E1D7;
        border-radius: 12px;
        overflow: hidden;
        margin: .65rem 0 1.1rem 0;
    }
    table.hwd-data-table {
        width: 100%;
        border-collapse: collapse;
        background: #FFFEFA !important;
        color: #26332F !important;
        font-size: .88rem;
    }
    table.hwd-data-table thead th {
        background: #183D35 !important;
        color: #FFFEFA !important;
        font-weight: 650;
        text-align: left;
        padding: 11px 12px;
        border: 1px solid #31584F;
    }
    table.hwd-data-table tbody td {
        background: #FFFEFA !important;
        color: #26332F !important;
        padding: 10px 12px;
        border: 1px solid #E5E1D7;
    }
    table.hwd-data-table tbody tr:nth-child(even) td {
        background: #F7F4EC !important;
    }
    div.stFormSubmitButton > button {
        background:var(--terracotta); color:white; border:1px solid var(--terracotta);
        border-radius:999px; padding:.62rem 1.3rem; font-weight:700; min-height:2.8rem;
    }
    div.stFormSubmitButton > button:hover { background:var(--forest); border-color:var(--forest); color:white; }
    div[data-baseweb="select"] > div { background:#FFFEFA; border-color:#D8D5CC; border-radius:10px; }
    label, [data-testid="stWidgetLabel"] p { color:var(--ink) !important; font-weight:600 !important; }
    @media(max-width:700px) {
        .block-container { padding-left:1rem; padding-right:1rem; }
        .hwd-hero { padding:1.6rem 1.35rem; }
        .hwd-hero-grid { grid-template-columns:1fr; }
        .hwd-hero-art { max-width:170px; justify-self:start; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_hero() -> None:
    st.markdown(
        """
        <section class="hwd-hero">
          <div class="hwd-hero-grid">
            <div>
              <div class="hwd-hero-kicker">Phase A · Machine-learning demonstrator</div>
              <h1>Bringing data closer<br>to health decisions.</h1>
              <p>
                Exploring how demographic and geographic information can help
                us understand patterns in malaria RDT outcomes.
              </p>
              <div class="hwd-pill-row">
                <span class="hwd-pill gold">Kenya-focused research</span>
                <span class="hwd-pill">Baseline model</span>
                <span class="hwd-pill">Research prototype</span>
              </div>
            </div>
            <div class="hwd-hero-art" aria-hidden="true">
              <svg viewBox="0 0 300 230" xmlns="http://www.w3.org/2000/svg" fill="none">
                <circle cx="158" cy="112" r="87" stroke="#D7B56D" stroke-opacity=".52"/>
                <circle cx="158" cy="112" r="67" stroke="#F7F4EC" stroke-opacity=".35"/>
                <circle cx="158" cy="112" r="47" stroke="#D7B56D" stroke-opacity=".55"/>
                <path d="M24 142C62 96 87 90 121 101C151 111 172 149 210 139C238 132 257 104 280 72" stroke="#F7F4EC" stroke-opacity=".58" stroke-width="1.4" stroke-linecap="round"/>
                <path d="M28 166C70 122 95 118 128 128C164 139 185 174 221 160C246 150 263 126 282 103" stroke="#D7B56D" stroke-opacity=".75" stroke-width="1.4" stroke-linecap="round"/>
                <path d="M42 61C73 83 92 81 116 65C142 48 169 44 194 59C220 75 235 95 270 91" stroke="#F7F4EC" stroke-opacity=".34" stroke-width="1.2" stroke-linecap="round"/>
                <path d="M145 158C119 135 112 112 124 88C145 94 160 108 163 129C166 144 159 154 145 158Z" fill="#D7B56D"/>
                <path d="M147 154C145 133 139 116 126 96" stroke="#183D35" stroke-width="2" stroke-linecap="round"/>
                <path d="M171 120C173 93 193 75 219 76C220 101 207 120 184 127C179 128 174 125 171 120Z" fill="#F7F4EC" fill-opacity=".88"/>
                <path d="M176 119C190 104 201 92 216 81" stroke="#183D35" stroke-width="2" stroke-linecap="round"/>
                <circle cx="158" cy="112" r="5" fill="#D7B56D"/>
              </svg>
            </div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


with st.sidebar:
    st.markdown(
        """
        <div style="font-size:.75rem;letter-spacing:.18em;font-weight:800;color:#D7B56D;">
            HEALTH WITHOUT DISTANCE
        </div>
        <div style="font-size:1.5rem;font-weight:750;line-height:1.15;margin-top:1rem;">
            Research<br>platform
        </div>
        <div style="font-size:.84rem;color:#D8E1DB;margin-top:.7rem;line-height:1.55;">
            A Kenya-focused project exploring data and machine learning
            for malaria-related public-health research.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    page = st.radio(
        "EXPLORE THE PROJECT",
        [
            "Project overview",
            "Research & data",
            "Model performance",
            "Model demonstrator",
            "Explainable AI",
            "Research impact",
            "Limitations & next phase",
        ],
        label_visibility="visible",
    )
    st.markdown("---")
    st.markdown("**CURRENT PHASE**")
    st.markdown("Phase A · Baseline demonstrator")
    st.markdown(
        """
        <div style="font-size:.78rem;color:#D8E1DB;line-height:1.55;margin-top:1rem;">
        Research prototype only. Not a clinical decision-support system.
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown(
    '<div style="color:#183D35;font-size:.74rem;font-weight:800;letter-spacing:.18em;text-transform:uppercase;margin-bottom:.75rem;">HEALTH WITHOUT DISTANCE · KENYA</div>',
    unsafe_allow_html=True,
)
render_hero()

if page == "Project overview":
    st.markdown('<div class="hwd-kicker">01 / Project overview</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hwd-notice">
          <strong>Research use only.</strong> This prototype has not been clinically
          validated. It is not a medical device and must not be used to diagnose
          malaria or guide decisions about an individual's care.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### A research project with two distinct phases")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            """
            <div class="hwd-card">
              <div class="hwd-kicker">Current work</div>
              <h3>Phase A · Baseline demonstrator</h3>
              <p class="hwd-muted">
                A portfolio application built around the existing baseline
                model and its four available predictors. It demonstrates the
                workflow from research notebooks to a reusable model and
                interactive application.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="hwd-card">
              <div class="hwd-kicker">Future research</div>
              <h3>Phase B · Improved model design</h3>
              <p class="hwd-muted">
                A separate research phase to define what an improved malaria
                assessment model might require, including additional clinical,
                environmental and contextual data to be collected and validated.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("### What this demonstrator currently uses")
    cols = st.columns(4)
    for col, label, detail in zip(
        cols,
        ["Age group", "Sex", "Residence", "Malaria zone"],
        ["0–14 years, grouped", "Recorded category", "Urban / rural", "Epidemiological zone"],
    ):
        with col:
            st.markdown(
                f'<div class="hwd-card"><h3>{label}</h3><div class="hwd-muted">{detail}</div></div>',
                unsafe_allow_html=True,
            )

elif page == "Model performance":
    st.markdown('<div class="hwd-kicker">03 / Model performance</div>', unsafe_allow_html=True)
    st.markdown("## How did the baseline models perform?")
    st.markdown(
        """
        The Phase A integration test compared logistic regression, a decision
        tree and a random forest using the same baseline predictors and a
        held-out split grouped by primary sampling unit (PSU). The results below
        summarise discrimination and precision-recall performance on that test
        sample.
        """
    )

    st.markdown(
        """
        <div class="hwd-notice">
          <strong>How to interpret these results:</strong> ROC-AUC measures how
          well a model ranks positive observations above negative observations.
          Average precision summarises precision across recall levels and is
          especially useful when the positive class is less common. Neither
          metric alone establishes clinical usefulness or a safe decision rule.
        </div>
        """,
        unsafe_allow_html=True,
    )

    performance_df = pd.DataFrame(
        [
            {"Model": "Logistic regression", "Metric": "ROC-AUC", "Unweighted": 0.8754, "Survey-weighted": 0.8651},
            {"Model": "Decision tree", "Metric": "ROC-AUC", "Unweighted": 0.8764, "Survey-weighted": 0.8773},
            {"Model": "Random forest", "Metric": "ROC-AUC", "Unweighted": 0.8747, "Survey-weighted": 0.8951},
            {"Model": "Logistic regression", "Metric": "Average precision", "Unweighted": 0.4106, "Survey-weighted": 0.4035},
            {"Model": "Decision tree", "Metric": "Average precision", "Unweighted": 0.4043, "Survey-weighted": 0.3942},
            {"Model": "Random forest", "Metric": "Average precision", "Unweighted": 0.4020, "Survey-weighted": 0.3967},
        ]
    )

    st.markdown("### Discrimination · ROC-AUC")
    roc_df = performance_df[performance_df["Metric"] == "ROC-AUC"].melt(
        id_vars=["Model"], value_vars=["Unweighted", "Survey-weighted"],
        var_name="Evaluation", value_name="ROC-AUC"
    )
    roc_chart = (
        alt.Chart(roc_df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("ROC-AUC:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".2f")),
            y=alt.Y("Model:N", sort=["Logistic regression", "Decision tree", "Random forest"], title=None),
            color=alt.Color(
                "Evaluation:N",
                scale=alt.Scale(domain=["Unweighted", "Survey-weighted"], range=["#B9684D", "#183D35"]),
                legend=alt.Legend(orient="top"),
            ),
            yOffset="Evaluation:N",
            tooltip=["Model", "Evaluation", alt.Tooltip("ROC-AUC:Q", format=".4f")],
        )
        .properties(height=190, background="#FFFEFA")
        .configure_view(stroke="#E5E1D7")
        .configure_axis(labelColor="#52615A", titleColor="#26332F", gridColor="#EAE6DD")
    )
    st.altair_chart(roc_chart, use_container_width=True)

    st.markdown("### Precision-recall · Average precision")
    ap_df = performance_df[performance_df["Metric"] == "Average precision"].melt(
        id_vars=["Model"], value_vars=["Unweighted", "Survey-weighted"],
        var_name="Evaluation", value_name="Average precision"
    )
    ap_chart = (
        alt.Chart(ap_df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Average precision:Q", scale=alt.Scale(domain=[0, 0.5]), axis=alt.Axis(format=".2f")),
            y=alt.Y("Model:N", sort=["Logistic regression", "Decision tree", "Random forest"], title=None),
            color=alt.Color(
                "Evaluation:N",
                scale=alt.Scale(domain=["Unweighted", "Survey-weighted"], range=["#B9684D", "#183D35"]),
                legend=None,
            ),
            yOffset="Evaluation:N",
            tooltip=["Model", "Evaluation", alt.Tooltip("Average precision:Q", format=".4f")],
        )
        .properties(height=190, background="#FFFEFA")
        .configure_view(stroke="#E5E1D7")
        .configure_axis(labelColor="#52615A", titleColor="#26332F", gridColor="#EAE6DD")
    )
    st.altair_chart(ap_chart, use_container_width=True)

    st.markdown("### Numerical comparison")
    display_df = performance_df.copy()
    display_df["Unweighted"] = display_df["Unweighted"].map(lambda x: f"{x:.4f}")
    display_df["Survey-weighted"] = display_df["Survey-weighted"].map(lambda x: f"{x:.4f}")
    performance_html = display_df.to_html(index=False, border=0, classes="hwd-data-table", escape=True)
    st.markdown(
        f'<div class="hwd-table-wrap">{performance_html}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("## What do these results suggest?")
    insight_cols = st.columns(2, gap="large")
    with insight_cols[0]:
        st.markdown(
            """
            <div class="hwd-card">
              <h3>Weighted ROC-AUC favours Random Forest</h3>
              <p class="hwd-muted">
                Random Forest has the highest survey-weighted ROC-AUC in this
                integration test (0.8951). The decision tree has the highest
                unweighted ROC-AUC (0.8764), while logistic regression has the
                highest average precision in both views.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with insight_cols[1]:
        st.markdown(
            """
            <div class="hwd-card">
              <h3>No single metric selects a winner</h3>
              <p class="hwd-muted">
                The models trade places across metrics and weighting approaches.
                Model selection therefore requires a pre-defined evaluation
                objective, validation evidence and consideration of the intended
                research use—not simply choosing the largest ROC-AUC.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("## Classification threshold: an important warning")
    st.markdown(
        """
        In the integration test, all three models predicted zero positive cases
        at the default classification threshold of 0.50. At that threshold,
        observed sensitivity was 0 and specificity was 1.00 for each model.
        This illustrates why good ranking performance does not automatically
        translate into useful classifications at a particular threshold.
        """
    )
    st.markdown(
        """
        <div class="hwd-notice">
          <strong>Threshold not validated:</strong> 0.50 is shown here as the
          default evaluation threshold used in the test, not as a clinical
          threshold. It must not be used to decide who should be tested,
          referred or treated. Any future threshold analysis must use an
          appropriate training/validation strategy, preserve the held-out test
          set and be evaluated for the intended context.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("## Evaluation scope and caveats")
    st.markdown(
        """
        - These figures come from the Phase A integration test on the held-out PSU-grouped test sample.
        - Weighted and unweighted results answer related but different evaluation questions; they should be reported together rather than treated as interchangeable.
        - ROC-AUC and average precision measure ranking performance, not calibration or clinical benefit.
        - The threshold-based result shows that classification behaviour needs further investigation.
        - The figures do not establish external validity, fairness, clinical safety or improved patient outcomes.
        """
    )
    st.caption(
        "Source: Phase A integration-test results recorded during the project workflow. "
        "Values are shown to four decimal places. The application does not load the restricted raw survey data."
    )


elif page == "Model demonstrator":
    st.markdown('<div class="hwd-kicker">04 / Phase A model demonstrator</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hwd-notice">
          This is a research demonstration, not a medical device. The displayed
          probability is a model output for the research target, not a diagnosis
          or validated individual infection probability.
        </div>
        """,
        unsafe_allow_html=True,
    )
    left, right = st.columns([1.2, 0.8], gap="large")
    with left:
        st.markdown(
            """
            <div class="hwd-card">
              <h3>Observation characteristics</h3>
              <p class="hwd-muted">
                Complete the four fields. These are the only predictors included
                in the current Phase A baseline model.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.form("phase_a_prediction_form", border=True):
            age_group = st.selectbox("Age group", AGE_GROUPS, index=None, placeholder="Choose an age group")
            sex = st.selectbox("Sex", SEX_OPTIONS, index=None, placeholder="Choose a category")
            residence = st.selectbox("Residence", RESIDENCE_OPTIONS, index=None, placeholder="Choose a category")
            zone = st.selectbox("Malaria epidemiological zone", ZONE_OPTIONS, index=None, placeholder="Choose a zone")
            submitted = st.form_submit_button("Generate model estimate", use_container_width=True)

    with right:
        st.markdown(
            """
            <div class="hwd-card">
              <h3>Four predictors</h3>
              <p class="hwd-muted">Age group<br>Sex<br>Residence<br>Malaria epidemiological zone</p>
            </div>
            <div class="hwd-card">
              <h3>Not included</h3>
              <p class="hwd-muted">
                Temperature, fever, chills, other symptoms and malaria test
                results are not predictors in this Phase A model.
              </p>
            </div>
            <div class="hwd-card">
              <h3>Data privacy</h3>
              <p class="hwd-muted">
                The application loads the exported model artifact. It does not
                read the restricted raw KIMS/DHS dataset.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if submitted:
        missing = [
            label
            for label, value in [
                ("Age group", age_group),
                ("Sex", sex),
                ("Residence", residence),
                ("Malaria epidemiological zone", zone),
            ]
            if value is None
        ]
        if missing:
            st.warning("Please complete: " + ", ".join(missing) + ".")
        else:
            try:
                result = predict_from_inputs(
                    age_group=age_group,
                    sex=sex,
                    residence=residence,
                    zone=zone,
                )
                probability = result["estimated_probability"]
                percentage = result["estimated_percentage"]
                st.markdown("---")
                st.markdown('<div class="hwd-kicker">03 / Model output</div>', unsafe_allow_html=True)
                st.markdown(
                    f"""
                    <div class="hwd-result">
                      <div class="hwd-result-label">Estimated probability of the RDT-positive target</div>
                      <div class="hwd-result-value">{percentage:.2f}%</div>
                      <div class="hwd-muted">Model-generated research output · Not a diagnosis</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.progress(min(max(probability, 0.0), 1.0))
                with st.expander("Review the four inputs used"):
                    st.dataframe(
                        [{"Predictor": key.replace("_", " ").title(), "Selected value": value}
                         for key, value in result["input_features"].items()],
                        hide_index=True,
                        use_container_width=True,
                    )
                st.markdown(
                    """
                    <div class="hwd-notice">
                      <strong>Interpretation:</strong> This is the model's estimated
                      probability for the research target. It is not a validated
                      individual infection probability or clinical risk category.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            except FileNotFoundError as error:
                st.error(str(error))
            except Exception as error:
                st.error(f"The prediction could not be generated: {error}")

elif page == "Research & data":
    st.markdown('<div class="hwd-kicker">02 / Research & methodology</div>', unsafe_allow_html=True)

    st.markdown("## The problem we are exploring")
    st.markdown(
        """
        <div class="hwd-card">
          <h3>Distance, information and malaria-related decisions</h3>
          <p class="hwd-muted">
            In remote settings, decisions about malaria testing and referral take
            place within practical constraints: health information may be incomplete,
            access to diagnostic services may be uneven, and local malaria patterns
            differ geographically. Data-driven methods may help researchers examine
            how available demographic and geographic information relates to observed
            malaria test outcomes.
          </p>
          <p class="hwd-muted">
            Health Without Distance investigates this research opportunity. It does
            not assume that a statistical model can replace a diagnostic test,
            a trained health worker or local clinical protocols.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("## Research question")
    st.markdown(
        """
        <div class="hwd-hero" style="padding:1.6rem 1.8rem;margin:.5rem 0 1.4rem;">
          <div class="hwd-hero-kicker">Central research question</div>
          <h1 style="font-size:clamp(1.35rem,2.5vw,2rem);line-height:1.3;font-weight:650;">
            Can malaria-related health, environmental, geographic and accessibility
            data be used to build interpretable predictive models to support malaria
            testing, referral or public-health decision-making in remote settings?
          </h1>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("## Phase A · What this prototype investigates")
    st.markdown(
        """
        Phase A is a deliberately bounded baseline study. It examines whether four
        demographic and geographic variables contain useful information for
        modelling the malaria RDT-positive outcome in the analysed survey sample.
        """
    )
    feature_cols = st.columns(4, gap="medium")
    feature_items = [
        ("Age group", "Under 5, 5–9, 10–14 years"),
        ("Sex", "Male / Female"),
        ("Residence", "Urban / Rural"),
        ("Malaria zone", "Five epidemiological zone categories"),
    ]
    for col, (heading, detail) in zip(feature_cols, feature_items):
        with col:
            st.markdown(
                f'<div class="hwd-card" style="min-height:132px;"><div class="hwd-kicker">Predictor</div><h3>{heading}</h3><div class="hwd-muted">{detail}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("### Outcome being modelled")
    st.markdown(
        """
        The target is the binary malaria rapid diagnostic test (RDT) result
        (`hml35`), represented as a research outcome: RDT-positive versus
        RDT-negative. The four predictors above are the only inputs used by the
        Phase A baseline application.
        """
    )
    st.markdown(
        """
        <div class="hwd-notice">
          <strong>Scope boundary:</strong> Temperature, fever, chills, other symptoms,
          treatment history and test results are not entered as model predictors
          in this demonstrator. The RDT result is the historical outcome used to
          train and evaluate the research models; it is not an input to a new
          prediction in the app.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("## Methodology")
    st.markdown(
        "The research workflow moves from survey-data preparation to model comparison, evaluation and interpretation."
    )
    method_steps = [
        (
            "01",
            "Data preparation",
            "Use the Kenya survey/KMIS microdata locally. Restrict the modelling sample to eligible children aged 0–14 with a valid binary RDT result; recode the outcome, group age, map categorical variables and prepare survey weights.",
        ),
        (
            "02",
            "Leakage-aware data split",
            "Create an 80/20 training and held-out test split grouped by primary sampling unit (PSU). Keeping PSUs separate reduces the risk that observations from the same sampled cluster appear in both sets.",
        ),
        (
            "03",
            "Model development",
            "Compare logistic regression, a decision tree and a random forest. Categorical imputation and one-hot encoding are fitted within each modelling pipeline using training data.",
        ),
        (
            "04",
            "Evaluation",
            "Assess discrimination and classification behaviour using ROC-AUC, average precision, sensitivity, specificity, precision, F1 and other complementary metrics, with weighted and unweighted views where appropriate.",
        ),
        (
            "05",
            "Explainability",
            "Examine logistic-regression category contrasts, decision-tree paths, tree impurity importance and permutation importance. Permutation importance is the primary global explanation presented in this app.",
        ),
        (
            "06",
            "Portfolio demonstrator",
            "Refit the selected baseline pipeline on all eligible observations for the Phase A application. The app loads this exported model artifact; it does not read the restricted raw survey data.",
        ),
    ]
    for number, heading, detail in method_steps:
        st.markdown(
            f"""
            <div class="hwd-card" style="display:grid;grid-template-columns:52px 1fr;gap:1rem;align-items:start;">
              <div style="background:#F2E8D8;color:#A85F46;border-radius:12px;padding:.65rem .5rem;text-align:center;font-weight:800;">{number}</div>
              <div><h3>{heading}</h3><p class="hwd-muted" style="margin:.25rem 0 0;">{detail}</p></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("## Dataset and sample construction")
    sample_cols = st.columns(3, gap="medium")
    sample_facts = [
        ("11,587", "Eligible observations"),
        ("9,246", "Training observations"),
        ("2,341", "Held-out test observations"),
    ]
    for col, (value, label) in zip(sample_cols, sample_facts):
        with col:
            st.markdown(
                f'<div class="hwd-card" style="text-align:center;"><div style="font-size:2rem;font-weight:750;color:#183D35;">{value}</div><div class="hwd-muted">{label}</div></div>',
                unsafe_allow_html=True,
            )
    st.markdown(
        """
        <div class="hwd-card">
          <h3>Survey design and weighting</h3>
          <p class="hwd-muted">
            The modelling workflow retains the survey weight and primary sampling
            unit information. Training weights are normalised to a mean of one
            before being passed to the model. The held-out split contains 237
            training PSUs and 60 test PSUs, with no PSU overlap.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "The sample counts describe the Phase A modelling dataset and grouped split used in the project workflow. "
        "They are not a claim that the prototype represents every child or every malaria setting in Kenya."
    )

    st.markdown("## What this methodology can and cannot establish")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            """
            <div class="hwd-card">
              <div class="hwd-kicker">What it can examine</div>
              <h3>Patterns in the analysed sample</h3>
              <p class="hwd-muted">
                Whether the selected variables help distinguish RDT outcomes in
                this dataset, how model performance changes across evaluation
                metrics, and which predictors the fitted models rely on.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="hwd-card">
              <div class="hwd-kicker">What it cannot establish</div>
              <h3>Clinical effectiveness or causation</h3>
              <p class="hwd-muted">
                The analysis does not prove that a predictor causes malaria,
                establish a clinical decision threshold, validate individual
                infection probabilities, or demonstrate improved patient outcomes.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


elif page == "Explainable AI":
    st.markdown('<div class="hwd-kicker">05 / Explainable AI</div>', unsafe_allow_html=True)
    st.markdown("### What does the baseline model rely on?")
    st.markdown(
        """
        Notebook 09 examined model behaviour using logistic-regression
        reference-category contrasts, tree-based impurity importance,
        permutation importance and local explanations. The charts below
        present the **baseline Random Forest** global importance results
        from the notebook's held-out PSU test sample.
        """
    )

    # Aggregate values transcribed from the executed aggregate tables in Notebook 09.
    # These are research-evaluation results, not recomputed explanations for
    # the final all-eligible-records model artifact used by the live app.
    permutation_df = pd.DataFrame({
        "Predictor": ["Malaria zone", "Residence", "Age group", "Sex"],
        "Mean decrease in weighted ROC-AUC": [0.3555, 0.0217, 0.0139, 0.0033],
        "Repeat-to-repeat standard deviation": [0.0374, 0.0044, 0.0052, 0.0019],
    })
    impurity_df = pd.DataFrame({
        "Predictor": ["Malaria zone", "Age group", "Residence", "Sex"],
        "Aggregated impurity importance": [0.8477, 0.0702, 0.0654, 0.0167],
    })

    st.markdown('<div class="hwd-kicker">Global explanation · Primary method</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hwd-card">
          <h3>Permutation importance</h3>
          <p class="hwd-muted">
            Notebook 09 shuffled one original predictor at a time and measured
            how much survey-weighted ROC-AUC on the held-out test set decreased.
            A larger positive decrease means the model's ability to rank
            RDT-positive observations was more disrupted when that predictor
            was shuffled.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    permutation_chart = (
        alt.Chart(permutation_df)
        .mark_bar(color="#B9684D", cornerRadiusEnd=5, size=22)
        .encode(
            x=alt.X(
                "Mean decrease in weighted ROC-AUC:Q",
                title="Decrease in weighted ROC-AUC",
                scale=alt.Scale(domain=[0, 0.38], nice=False),
                axis=alt.Axis(format=".2f", tickCount=6, grid=True),
            ),
            y=alt.Y("Predictor:N", sort=["Malaria zone", "Residence", "Age group", "Sex"], title=None),
            tooltip=[
                alt.Tooltip("Predictor:N"),
                alt.Tooltip("Mean decrease in weighted ROC-AUC:Q", format=".4f"),
                alt.Tooltip("Repeat-to-repeat standard deviation:Q", format=".4f"),
            ],
        )
        .properties(height=190, background="#FFFEFA")
        .configure_view(stroke="#E5E1D7")
        .configure_axis(
            labelColor="#52615A",
            titleColor="#26332F",
            gridColor="#EAE6DD",
            domainColor="#D8D5CC",
        )
    )
    st.altair_chart(permutation_chart, use_container_width=True)

    permutation_display = permutation_df.rename(columns={
        "Mean decrease in weighted ROC-AUC": "Mean weighted ROC-AUC decrease",
        "Repeat-to-repeat standard deviation": "Standard deviation (5 repeats)",
    }).round(4)
    permutation_html = permutation_display.to_html(
        index=False,
        border=0,
        classes="hwd-data-table",
        escape=True,
    )
    st.markdown(
        f'<div class="hwd-table-wrap">{permutation_html}</div>',
        unsafe_allow_html=True,
    )


    st.markdown(
        """
        **How to read this result:** malaria zone was the most influential
        predictor for the baseline Random Forest in this held-out evaluation.
        Its mean weighted ROC-AUC decrease was 0.3555, substantially larger
        than the decreases observed for residence, age group and sex.
        """
    )

    st.markdown('<div class="hwd-kicker">Supporting method · Tree impurity</div>', unsafe_allow_html=True)
    st.markdown(
        """
        Notebook 09 also aggregated the Random Forest's encoded-category
        impurity importance back to the four original predictors.
        """
    )
    impurity_chart = (
        alt.Chart(impurity_df)
        .mark_bar(color="#183D35", cornerRadiusEnd=5, size=22)
        .encode(
            x=alt.X(
                "Aggregated impurity importance:Q",
                title="Aggregated impurity importance",
                scale=alt.Scale(domain=[0, 0.90], nice=False),
                axis=alt.Axis(format=".2f", tickCount=6, grid=True),
            ),
            y=alt.Y("Predictor:N", sort=["Malaria zone", "Age group", "Residence", "Sex"], title=None),
            tooltip=[
                alt.Tooltip("Predictor:N"),
                alt.Tooltip("Aggregated impurity importance:Q", format=".4f"),
            ],
        )
        .properties(height=190, background="#FFFEFA")
        .configure_view(stroke="#E5E1D7")
        .configure_axis(
            labelColor="#52615A",
            titleColor="#26332F",
            gridColor="#EAE6DD",
            domainColor="#D8D5CC",
        )
    )
    st.altair_chart(impurity_chart, use_container_width=True)

    impurity_display = impurity_df.round(4)
    impurity_html = impurity_display.to_html(
        index=False,
        border=0,
        classes="hwd-data-table",
        escape=True,
    )
    st.markdown(
        f'<div class="hwd-table-wrap">{impurity_html}</div>',
        unsafe_allow_html=True,
    )


    st.markdown(
        """
        <div class="hwd-notice">
          <strong>Interpretation caution.</strong> Impurity importance describes
          how the fitted trees used predictors to make splits. It can favour
          variables with more categories or split opportunities. Permutation
          importance is therefore the primary global explanation shown here.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="hwd-kicker">How individual explanations work</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            """
            <div class="hwd-card">
              <h3>Logistic regression contrasts</h3>
              <p class="hwd-muted">
                Notebook 09 re-expresses fitted logistic coefficients as
                category contrasts against stated reference categories.
                The local decomposition reconstructs the logistic model's
                probability exactly. These are model contrasts, not causal effects.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="hwd-card">
              <h3>Decision-tree path</h3>
              <p class="hwd-muted">
                A tree path shows the sequence of splits an observation follows
                to a terminal leaf. It explains the fitted tree's route, not
                the biological cause of an outcome.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="hwd-card">
          <h3>SHAP for the Random Forest</h3>
          <p class="hwd-muted">
            Notebook 09 included optional TreeSHAP code, but its executed
            notebook output does not show a completed SHAP explanation.
            We therefore do not display SHAP values as research findings.
            This can be revisited after running and validating the optional
            analysis in the project environment.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="hwd-kicker">Research and deployment boundaries</div>', unsafe_allow_html=True)
    st.markdown(
        """
        - These global importance values describe the baseline Random Forest
          fitted on the notebook's training split and evaluated on its held-out
          PSU test sample.
        - The live application loads a separate Random Forest refitted on all
          eligible observations. The charts are research evaluation findings;
          they are not recomputed explanations of that final refitted artifact.
        - No individual-level records, predictions or explanations from the
          notebook's selected test observation are exported into this app.
        - Importance does not show causation, clinical risk factors, fairness,
          calibration or clinical usefulness.
        - A low permutation importance does not prove a predictor is irrelevant;
          related predictors can share information.
        """
    )
    st.caption(
        "Source: executed Notebook 09, baseline Random Forest aggregate "
        "permutation and impurity importance tables. Values are rounded to four decimals."
    )


elif page == "Research impact":
    st.markdown('<div class="hwd-kicker">06 / Research impact</div>', unsafe_allow_html=True)
    st.markdown("## Bringing data closer to health decisions")

    st.markdown(
        """
        <div class="hwd-hero" style="padding:2rem 2.1rem;margin:.5rem 0 1.5rem;">
          <div class="hwd-hero-kicker">The Health Without Distance mission</div>
          <h1 style="font-size:clamp(1.7rem,3vw,2.5rem);line-height:1.16;font-weight:700;max-width:760px;">
            Exploring how useful health information and interpretable data science
            could support malaria-related research in remote settings.
          </h1>
          <p style="color:#D8E1DB;max-width:760px;margin-top:1rem;">
            The long-term ambition is to help bridge information gaps—not to
            replace diagnostic testing, qualified health workers or local care systems.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("## Why this research matters")
    st.markdown(
        """
        Malaria-related decisions are made in settings that differ in geography,
        service availability, environmental conditions and access to timely
        diagnostic information. For remote communities, distance can make the
        path to assessment and care more difficult.

        Health Without Distance starts from a research question: can data be
        organised and analysed in ways that make malaria-related patterns more
        understandable, while keeping the information needs and realities of
        remote health workers in view?
        """
    )

    st.markdown("## What Phase A contributes")
    contribution_cols = st.columns(3, gap="medium")
    contributions = [
        (
            "A reproducible workflow",
            "A documented path from survey-data preparation and model development to evaluation, interpretation and a reusable application artifact.",
        ),
        (
            "Evidence about model behaviour",
            "A comparison of three baseline algorithms, evaluation across complementary metrics and an examination of which available predictors influence model ranking.",
        ),
        (
            "A transparent demonstrator",
            "An interactive way to communicate the four-predictor baseline, its research output and its limitations without exposing restricted raw survey records.",
        ),
    ]
    for col, (heading, detail) in zip(contribution_cols, contributions):
        with col:
            st.markdown(
                f"""
                <div class="hwd-card" style="min-height:230px;">
                  <div class="hwd-kicker">Phase A contribution</div>
                  <h3>{heading}</h3>
                  <p class="hwd-muted">{detail}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("## From research prototype to future possibility")
    st.markdown(
        "The project is organised as a sequence of research contributions. Each stage asks a different question; later stages depend on evidence and validation that Phase A has not yet established."
    )

    pathway = [
        (
            "01",
            "Understand patterns",
            "Phase A explores how four demographic and geographic variables relate to the observed RDT outcome in the analysed survey sample.",
            "Current work",
        ),
        (
            "02",
            "Identify information gaps",
            "Phase B will examine what remote healthcare workers need to know, what can realistically be collected and which data sources could provide it.",
            "Future research",
        ),
        (
            "03",
            "Design and validate",
            "A future model could be developed around a clearly defined task, appropriate data, external validation and evaluation with intended users and settings.",
            "Future possibility",
        ),
        (
            "04",
            "Study practical usefulness",
            "Only subsequent implementation and real-world evaluation could establish whether a tool improves information flow, supports appropriate referral or contributes to better health-system decisions.",
            "Longer-term ambition",
        ),
    ]
    for number, heading, detail, status in pathway:
        st.markdown(
            f"""
            <div class="hwd-card" style="display:grid;grid-template-columns:52px 1fr auto;gap:1rem;align-items:start;">
              <div style="background:#F2E8D8;color:#A85F46;border-radius:12px;padding:.65rem .5rem;text-align:center;font-weight:800;">{number}</div>
              <div><h3>{heading}</h3><p class="hwd-muted" style="margin:.25rem 0 0;">{detail}</p></div>
              <div style="font-size:.72rem;font-weight:700;letter-spacing:.04em;color:#A85F46;white-space:nowrap;">{status}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("## The principles guiding the work")
    principles = [
        (
            "Interpretability",
            "Model outputs should be explainable enough to question, communicate and evaluate—not treated as unquestionable answers.",
        ),
        (
            "Context before complexity",
            "The information needs and working conditions of remote health workers should shape future data collection and model design.",
        ),
        (
            "Responsible use of data",
            "Restricted survey microdata remains private. The public-facing demonstrator uses an exported model artifact and does not load the raw KIMS/DHS records.",
        ),
        (
            "Validation before application",
            "A research prototype is not a clinical tool. Any future decision-support application would require appropriate technical, clinical, ethical and real-world evaluation.",
        ),
    ]
    principle_cols = st.columns(2, gap="medium")
    for col, (heading, detail) in zip(principle_cols * 2, principles):
        with col:
            st.markdown(
                f'<div class="hwd-card" style="min-height:155px;"><h3>{heading}</h3><p class="hwd-muted">{detail}</p></div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="hwd-notice">
          <strong>Impact statement:</strong> Phase A contributes a research
          foundation and a transparent demonstration. It has not yet shown
          improved access to testing, better referral decisions or improved
          patient outcomes. Those are questions for future research and
          evaluation—not claims made by this prototype.
        </div>
        """,
        unsafe_allow_html=True,
    )


elif page == "Limitations & next phase":
    st.markdown('<div class="hwd-kicker">07 / Limitations & future research</div>', unsafe_allow_html=True)
    st.markdown("## What the current study cannot yet do")

    limitation_items = [
        (
            "Limited predictor set",
            "Phase A uses only age group, sex, residence and malaria epidemiological zone. It does not include temperature, fever, chills, other symptoms, clinical history or detailed environmental and accessibility measures.",
        ),
        (
            "Restricted outcome and sample",
            "The target is the survey's binary malaria RDT result in the eligible 0–14-year-old sample. Findings should not automatically be generalised to adults, other populations, other time periods or different settings.",
        ),
        (
            "Prediction is not diagnosis",
            "The displayed score is a model output for the research target. It is not a validated individual infection probability, clinical risk category or substitute for an RDT and assessment by a qualified health worker.",
        ),
        (
            "Threshold not established for care",
            "The classification threshold has not been established for clinical use. A threshold of 0.50 is not a validated referral or testing rule, and the current prototype does not make clinical recommendations.",
        ),
        (
            "External and clinical validation still needed",
            "The model has not been prospectively or externally validated for patient-level decision-making. Performance may change across locations, populations, seasons and data-collection settings.",
        ),
        (
            "Association is not causation",
            "Feature importance describes model behaviour, not biological causes, causal risk factors, fairness, calibration or clinical usefulness. Correlated predictors can also share information.",
        ),
        (
            "Survey and measurement constraints",
            "The analysis is limited by the variables, definitions, measurement quality, sampling design and time period available in the source dataset. Important clinical or local context may not have been captured.",
        ),
    ]
    for heading, detail in limitation_items:
        st.markdown(
            f"""
            <div class="hwd-card">
              <h3>{heading}</h3>
              <p class="hwd-muted" style="margin:.25rem 0 0;">{detail}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("## Phase B · Designing a more informative assessment model")
    st.markdown(
        """
        Phase B is a separate research phase. It will begin with the information
        needs and decision context of remote healthcare workers, rather than
        simply adding more columns to the Phase A dataset.
        """
    )
    st.markdown(
        """
        <div class="hwd-hero" style="padding:1.7rem 1.9rem;">
          <div class="hwd-hero-kicker">The next research question</div>
          <h1 style="font-size:clamp(1.35rem,2.5vw,2rem);line-height:1.3;">
            What information would a remote healthcare worker need to collect
            to make malaria risk assessment more informative, interpretable
            and useful for referral or testing decisions?
          </h1>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Areas Phase B will investigate")
    phase_b_cols = st.columns(3, gap="medium")
    phase_b_items = [
        (
            "Clinical information",
            "Which symptoms, observations, patient history and point-of-care measurements are relevant to the intended assessment?",
        ),
        (
            "Environmental and geographic context",
            "Which local transmission, seasonal, ecological and spatial factors could add meaningful context?",
        ),
        (
            "Access and decision context",
            "What information about testing availability, travel distance, referral pathways and local service capacity is needed?",
        ),
    ]
    for col, (heading, detail) in zip(phase_b_cols, phase_b_items):
        with col:
            st.markdown(
                f'<div class="hwd-card" style="min-height:205px;"><h3>{heading}</h3><p class="hwd-muted">{detail}</p></div>',
                unsafe_allow_html=True,
            )

    st.markdown("### How Phase B will differ from Phase A")
    st.markdown(
        """
        1. Define the remote health worker's task and the decision the research is intended to inform.
        2. Identify the minimum useful information that can realistically and safely be collected.
        3. Map each information need to a clearly defined data element, source and collection method.
        4. Assess data quality, missingness, feasibility, privacy and potential bias.
        5. Develop and validate a new model only after the target, data architecture and evaluation strategy are specified.
        """
    )
    st.markdown(
        """
        <div class="hwd-notice">
          <strong>Research boundary:</strong> Phase A demonstrates the existing
          four-predictor baseline. Phase B investigates the requirements for a
          future model and its data architecture. Phase B variables are not
          predictors in this application and must not be presented as if the
          current model uses them.
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown(
    """
    <div class="hwd-footer">
      <strong style="color:#183D35;letter-spacing:.08em;">HEALTH WITHOUT DISTANCE</strong>
      <div style="margin-top:.35rem;">
        Kenya-focused research exploring data, machine learning and
        malaria-related public-health questions.
      </div>
      <div style="margin-top:.8rem;font-size:.76rem;">
        Phase A portfolio demonstrator · Research use only · Not clinically validated
        · No raw KIMS/DHS data is loaded by this application.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
