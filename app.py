import streamlit as st
import pandas as pd
import json
from pathlib import Path

st.set_page_config(
    page_title="MLB Breakout Hitter Predictor",
    page_icon="⚾",
    layout="wide"
)

st.sidebar.title("Navigation")

st.sidebar.markdown("""
- [Prediction Overview](#2027-prediction-overview)
- [Breakout Hitter Rankings](#breakout-hitter-rankings)
- [Model Performance](#model-performance)
- [Feature Importance](#feature-importance-analysis)
- [Age-Based Analysis](#age-based-breakout-analysis)
- [Project Methodology](#project-methodology)
- [About the Project](#about-the-project)
""")

st.sidebar.divider()

st.sidebar.caption("MLB Breakout Hitter Predictor | v1.0")
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

@st.cache_data
def load_data():
    predictions = pd.read_csv(
        OUTPUT_DIR / "2027_breakout_deployment.csv"
    )

    performance = pd.read_csv(
        OUTPUT_DIR / "model_performance.csv"
    )

    importance = pd.read_csv(
        OUTPUT_DIR / "feature_importance.csv"
    )

    age_analysis = pd.read_csv(
    OUTPUT_DIR / "2027_breakout_age_analysis.csv"
    )

    with open(OUTPUT_DIR / "project_metadata.json") as file:
        metadata= json.load(file)

    return predictions, performance, importance, age_analysis, metadata

predictions, performance, importance, age_analysis, metadata = load_data()

st.title("⚾ MLB Breakout Hitter Predictor")

st.subheader("2027 MLB Breakout Predictions")

st.markdown(
    "A machine learning approach to identifying "
    "potential breakout hitters across Major League Baseball."
)

st.divider()

st.header("2027 Prediction Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Players Evaluated",
    metadata["total_players"],
    border=True
)

col2.metric(
    "Predicted Breakouts",
    metadata["predicted_breakouts"],
    border=True
)

col3.metric(
    "Model Features",
    metadata["total_features"],
    border=True
)

col4.metric(
    "Highest Breakout Score",
    f'{metadata["highest_breakout_score"]:.3f}',
    border=True
)

st.divider()

st.header("Breakout Hitter Rankings")

st.write(
    "Explore the highest-ranked breakout "
    "candidates for the 2027 MLB season"
)

leaderboard = predictions.copy()

leaderboard = leaderboard.sort_values(
    "breakout_score",
    ascending=False
)

search_query =st.text_input(
    "Search for a player",
    placeholder="Enter player name..."
)

if search_query:
    leaderboard = leaderboard[
        leaderboard["player_name"].str.contains(
            search_query,
            case=False,
            na=False,
            regex=False
        )
    ]

tier_options =sorted(
    predictions["breakout_tier"].unique()
)

selected_tiers =st.multiselect(
    "Filter by Breakout Tier",
    options=tier_options,
    default=tier_options
)

leaderboard = leaderboard[
    leaderboard["breakout_tier"].isin(
        selected_tiers
    )
]

min_age = int(predictions["age"].min())
max_age = int(predictions["age"].max())

selected_age = st.slider(
    "Filter by Age",
    min_value=min_age,
    max_value=max_age,
    value=(min_age, max_age)
)

leaderboard = leaderboard[
    leaderboard["age"].between(
        selected_age[0],
        selected_age[1]
    )
]

st.caption(
    f"Showing {len(leaderboard)} of "
    f"{len(predictions)} players"
)

st.dataframe(
    leaderboard,
    hide_index=True,
    width="stretch",
    column_config={
        "breakout_rank": "Rank",
        "player_id": None,
        "player_name": "Player",
        "age": "Age",
        "season": None,
        "ops": st.column_config.NumberColumn(
            "OPS", format="%.3f"
        ),
        "obp": st.column_config.NumberColumn(
            "OBP", format="%.3f"
        ),
        "slg": st.column_config.NumberColumn(
            "SLG", format="%.3f"
        ),
        "avg": st.column_config.NumberColumn(
            "AVG", format="%.3f"
        ),
        "homeRuns": "HR",
        "breakout_score": st.column_config.NumberColumn(
            "Breakout Score", format="%.3f"
        ),
        "predicted_breakout": None,
        "breakout_tier": "Breakout Tier"
    }
)

st.divider()

st.header("Individual Player Analysis")

player_options = sorted(
    predictions["player_name"].unique()
)

selected_player = st.selectbox(
    "Select a player to analyze",
    options=player_options
)

player_data = predictions[
    predictions["player_name"] == selected_player
].iloc[0]

st.subheader(selected_player)

pcol1, pcol2, pcol3, pcol4 = st.columns(4)

pcol1.metric(
    "Breakout Rank",
    f'{int(player_data["breakout_rank"])}'
)

pcol2.metric(
    "Breakout Score",
    f'{player_data["breakout_score"]:.3f}'
)

pcol3.metric(
    "Breakout Tier",
    player_data["breakout_tier"]
)

pcol4.metric(
    "Age",
    int(player_data["age"])
)

st.subheader("2026 Hitting Statistics")

scol1, scol2, scol3, scol4, scol5 = st.columns(5)

scol1.metric(
    "AVG",
    f'{player_data["avg"]:.3f}'
)

scol2.metric(
    "OBP",
    f'{player_data["obp"]:.3f}'
)

scol3.metric(
    "SLG",
    f'{player_data["slg"]:.3f}'
)

scol4.metric(
    "OPS",
    f'{player_data["ops"]:.3f}'
)

scol5.metric(
    "Home Runs",
    int(player_data["homeRuns"])
)

st.divider()

st.header("Breakout Prediction Analysis")

st.subheader("Breakout Tier Distribution")

tier_counts = predictions[
    "breakout_tier"
].value_counts()

tier_counts =tier_counts.reindex([
    "Elite Candidate",
    "High Candidate",
    "Moderate Candidate",
    "Low Candidate",
    "Unlikely Candidate"
], fill_value=0)

st.bar_chart(tier_counts)

st.subheader("Top 10 Breakout Candidates")

top_10 = predictions.nlargest(
    10, "breakout_score"
)

st.bar_chart(
    top_10,
    x="player_name",
    y="breakout_score",
    horizontal=True,
    x_label="Player",
    y_label="Breakout Score",
    sort="-breakout_score"
)

st.subheader("Age vs. Breakout Score")

st.scatter_chart(
    predictions,
    x="age",
    y="breakout_score",
    color="breakout_tier",
    x_label="Player Age",
    y_label="Breakout Score"
)

st.subheader("2026 OPS vs. Breakout Score")

st.scatter_chart(
    predictions,
    x="ops",
    y="breakout_score",
    color="breakout_tier",
    x_label="2026 OPS",
    y_label="Breakout Score"
)

st.divider()

st.header("Model Performance")

st.write(
    "Evaluation results for the optimized "
    "Random Forest classification model."
)

test_metrics = performance.set_index(
    "metric"
)["testing"]

mcol1, mcol2, mcol3, mcol4 = st.columns(4)

mcol1.metric(
    "Test Accuracy",
    f'{test_metrics["Accuracy"]:.2%}'
)

mcol2.metric(
    "Test Precision",
    f'{test_metrics["Precision"]:.2%}'
)

mcol3.metric(
    "Test Recall",
    f"{test_metrics["Recall"]:.2%}"
)

mcol4.metric(
    "Test ROC AUC",
    f'{test_metrics["ROC_AUC"]:.3f}'
)

st.dataframe(
    performance,
    hide_index=True,
    width="stretch",
    column_config={
        "metric": "Evaluation Metric",
        "validation": st.column_config.NumberColumn(
            "Validation", format="%.4f"
        ),
        "testing": st.column_config.NumberColumn(
            "Testing", format="%.4f"
        )
    }
)

st.markdown("""
**Model Interpretation**

The optimized Random forest model achieved 
a test ROC AUC of 0.765, demonstrating
an ability to distinguish between breakout
and non-breakout hitters.

The model identified 63.64% of actual
breakout hitters in the testing dataset.
However, its precision of 25.77% indicates
that many predicted breakout candidates
did not achieve a breakout.

Predictions should be used as player
evaluation and scouting tool rather than
guaranteed outcomes.
""")

st.divider()

st.header("Feature Importance Analysis")

st.markdown(
    "Explore the statistical features that "
    "contributed most to the model's productions"
)

st.subheader("Top 15 Most Importan Features")

st.dataframe(
    importance.head(15),
    hide_index=True,
    width="stretch"
)

top_features = importance.nlargest(
    15, "importance"
)

st.bar_chart(
    top_features,
    x="feature",
    y="importance",
    horizontal=True,
    sort="-importance",
    x_label="Feature",
    y_label="Importance Score"
)

st.markdown("""
**Feature Importance Interpretation**

OPS, OBP, batting average, and slugging 
percentage were the most influential
features in the Random Forest model.

Historical performance changes and
engineered statistical interactions
also contributed to breakout predictions.

Feature importance measures a variable's
relative contribution to the model,
rather than a direct casual relationship
with future player improvement
""")

st.divider()

st.header("Age-Based Breakout Analysis")

st.markdown(
    "Explore how predicted breakout potential "
    "varies across different player ages."
)

st.dataframe(
    age_analysis.drop(
        columns=["Unnamed: 0"],
        errors="ignore"
    ).rename(columns={
        "age": "Age",
        "Total_Hitters": "Total Hitters",
        "Predicted_Breakouts": "Predicted Breakouts",
        "Average_Score": "Average Score",
        "Predicted_Breakout_Rate": "Predicted Breakout Rate"
    }),
    hide_index=True,
    width="stretch"
)

st.subheader("Average Breakout Score by Age")

st.line_chart(
    age_analysis,
    x="age",
    y="Average_Score",
    x_label="Player Age",
    y_label="Average Breakout Score"
)

st.subheader("Predicted Breakout Rate by Age")

st.bar_chart(
    age_analysis,
    x="age",
    y="Predicted_Breakout_Rate",
    x_label="Player Age",
    y_label=" Predicted Breakout Rate"
)

st.markdown("**Age Analysis Interpretation**")

st.write(
    "Predicted breakout potential varies across age groups, "
    "with no consistent linear relationship between age "
    "and breakout potential."
)

st.write(
    "Age groups with fewer elgible hitters may produce "
    "more volatile average scores and predicted breakout rates."
)

st.write(
    "Predicted breakout rates represent model classifications "
    "rather than actual observed breakout outcomes."
)

st.divider()

st.header("Project Methodology")

st.write(
    "The MLB Breakout Hitter Predictor uses machine learning "
    "to identify potential breakout hitters for the 2027 "
    "Major League Baseball season."
)

st.subheader("Model Development")

st.markdown("""
- Historical MLB hitting data collection
- Data cleaning and preprocessing
- Statistical feature engineering
- Chronological training, validation, and testing
- Machine learning model comparison
- Random Forest hyperparameter optimization
- Classification threshold optimization
- 2027 breakout candidate generation
""")

st.subheader("Model Configuration")

st.markdown("""
- **Model:** Optimized Random Forest Classifier
- **Total Features:** 98
- **Validation Period:** 2023-2024
- **Testing Period:** 2025-2026
- **Classification Threshold:** 0.49
- **Input Season:** 2026
- **Prediction Season:** 2027
- **Total Players Evaluated:** 361
""")

st.write(
    "Players with a breakout score of 0.49 or higher "
    "are classified as predicted breakout candidates. "
    "Breakout scores are model-generated estimates "
    "and should not be interpreted as calibrated probabilities."
)

st.subheader("Model Limitations")

st.markdown("""
- Breakout predictions are not guaranteed outcomes.
- Historical performance may not fully reflect future development.
- Injuries, playing time, and organizational changes may impact results.
- Class imbalance contributes to lower prediction precision.
- Breakout scores are not calibrated probabilities.
- smaller player samples may reduce analytical reliability.
""")

st.write(
    "This model is intended to support baseball analytics, "
    "player evaluation, or scouting research rather than "
    "replace traditional scouting or professional judgement."
)

st.divider()

st.subheader("About the Project")

st.write(
    "Developed by Riley Sarto as an independent "
    "baseball analytics and machine learning project"
)

st.markdown("""
- **Project:** MLB Breakout Hitter Predictor
- **Version:** 1.0
- **Prediction Season:** 2027
- **Technologies:** Python, Pandas, NumPy, Scikit-learn, Streamlit
""")

st.caption(
    "Independent baseball analytics research. "
    "Not affiliated with Major League Baseball."
)