"""
IPL Win Predictor - Streamlit Application
Predicts the winning probability of IPL teams during a live chase scenario
using a pre-trained machine learning pipeline.
"""

import streamlit as st
import pickle
import pandas as pd
import os

# --- Configuration ---
TEAMS = [
    'Sunrisers Hyderabad',
    'Mumbai Indians',
    'Royal Challengers Bangalore',
    'Kolkata Knight Riders',
    'Kings XI Punjab',
    'Chennai Super Kings',
    'Rajasthan Royals',
    'Delhi Capitals'
]

CITIES = [
    'Hyderabad', 'Bangalore', 'Mumbai', 'Indore', 'Kolkata', 'Delhi',
    'Chandigarh', 'Jaipur', 'Chennai', 'Cape Town', 'Port Elizabeth',
    'Durban', 'Centurion', 'East London', 'Johannesburg', 'Kimberley',
    'Bloemfontein', 'Ahmedabad', 'Cuttack', 'Nagpur', 'Dharamsala',
    'Visakhapatnam', 'Pune', 'Raipur', 'Ranchi', 'Abu Dhabi',
    'Sharjah', 'Mohali', 'Bengaluru'
]

# --- Page Configuration ---
st.set_page_config(
    page_title="🏏 IPL Win Predictor",
    page_icon="🏏",
    layout="centered",
    initial_sidebar_state="expanded"
)

# --- Custom CSS ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* Global */
.stApp {
    font-family: 'Inter', sans-serif;
}

/* Header */
.main-header {
    text-align: center;
    padding: 1.5rem 0;
    margin-bottom: 1rem;
}
.main-header h1 {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #1a5276 0%, #2e86c1 50%, #3498db 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.3rem;
}
.main-header p {
    color: #7f8c8d;
    font-size: 1.05rem;
    font-weight: 400;
}

/* Result Cards */
.result-card {
    padding: 1.8rem;
    border-radius: 16px;
    text-align: center;
    margin: 0.5rem 0;
    box-shadow: 0 8px 32px rgba(0,0,0,0.08);
    transition: transform 0.2s ease;
}
.result-card:hover {
    transform: translateY(-2px);
}
.result-card.win {
    background: linear-gradient(135deg, #27ae60 0%, #2ecc71 100%);
    color: white;
}
.result-card.lose {
    background: linear-gradient(135deg, #c0392b 0%, #e74c3c 100%);
    color: white;
}
.result-card .team-name {
    font-size: 1.1rem;
    font-weight: 600;
    opacity: 0.95;
    margin-bottom: 0.5rem;
}
.result-card .probability {
    font-size: 3rem;
    font-weight: 800;
    margin: 0.3rem 0;
}
.result-card .label {
    font-size: 0.85rem;
    opacity: 0.8;
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* Info box */
.info-box {
    background: linear-gradient(135deg, #eaf2f8 0%, #d4e6f1 100%);
    border-left: 4px solid #2e86c1;
    padding: 1rem 1.2rem;
    border-radius: 8px;
    margin: 1rem 0;
    font-size: 0.95rem;
    color: #1a5276;
}

/* Sidebar */
.sidebar-info {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    color: white;
    padding: 1.2rem;
    border-radius: 12px;
    margin: 0.5rem 0;
}
.sidebar-info h3 {
    color: #3498db;
    margin-bottom: 0.5rem;
}
.sidebar-info p {
    font-size: 0.85rem;
    opacity: 0.9;
    line-height: 1.5;
}
</style>
""", unsafe_allow_html=True)

# --- Load Model ---
@st.cache_resource
def load_model():
    """Load the pre-trained ML pipeline with error handling."""
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pipe.pkl')
    if not os.path.exists(model_path):
        return None, "Model file 'pipe.pkl' not found. Please ensure it exists in the project directory."
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        return model, None
    except Exception as e:
        return None, f"Error loading model: {str(e)}"


pipe, model_error = load_model()

# --- Sidebar ---
with st.sidebar:
    st.markdown("""
    <div class="sidebar-info">
        <h3>🏏 IPL Win Predictor</h3>
        <p>This app uses a Machine Learning model trained on historical IPL match data
        to predict the winning probability of teams during a live run chase.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### How to Use")
    st.markdown("""
    1. Select the **batting** and **bowling** teams
    2. Choose the **host city**
    3. Enter the **target** score
    4. Input current match situation:
       - Current **score**
       - **Overs** completed
       - **Wickets** fallen
    5. Click **Predict Probability**
    """)

    st.markdown("---")
    st.markdown("### About the Model")
    st.markdown("""
    - **Algorithm**: Logistic Regression Pipeline
    - **Features**: Teams, city, runs left, balls left, wickets left, CRR, RRR
    - **Training Data**: Historical IPL matches
    """)

# --- Main Content ---
st.markdown("""
<div class="main-header">
    <h1>🏏 IPL Win Predictor</h1>
    <p>Predict match outcomes in real-time during a run chase</p>
</div>
""", unsafe_allow_html=True)

if model_error:
    st.error(f"⚠️ {model_error}")
    st.stop()

# --- Match Setup ---
st.markdown("### 🏟️ Match Setup")

col1, col2 = st.columns(2)
with col1:
    batting_team = st.selectbox('🏏 Batting Team', sorted(TEAMS), key='batting')
with col2:
    bowling_team = st.selectbox('🎯 Bowling Team', sorted(TEAMS), key='bowling')

# Validation: teams must be different
if batting_team == bowling_team:
    st.warning("⚠️ Batting and bowling teams must be different. Please select different teams.")
    st.stop()

selected_city = st.selectbox('📍 Host City', sorted(CITIES))

st.markdown("---")

# --- Match Situation ---
st.markdown("### 📊 Current Match Situation")

target = st.number_input('🎯 Target Score', min_value=1, max_value=500, value=150, step=1)

col3, col4, col5 = st.columns(3)
with col3:
    score = st.number_input('🏏 Current Score', min_value=0, max_value=500, value=0, step=1)
with col4:
    overs = st.number_input('⏱️ Overs Completed', min_value=0.0, max_value=20.0, value=0.0, step=0.1,
                            format="%.1f")
with col5:
    wickets = st.number_input('❌ Wickets Fallen', min_value=0, max_value=10, value=0, step=1)

st.markdown("---")

# --- Prediction ---
predict_btn = st.button('🔮 Predict Probability', type='primary', use_container_width=True)

if predict_btn:
    # --- Input Validation ---
    errors = []

    if overs <= 0:
        errors.append("Overs completed must be greater than 0 to calculate run rates.")
    if overs > 20:
        errors.append("Overs cannot exceed 20 in a T20 match.")
    if score >= target:
        errors.append("Current score is already equal to or exceeds the target.")
    if wickets >= 10:
        errors.append("All 10 wickets have already fallen — innings is over.")

    balls_left = 120 - int(overs * 6)
    if balls_left <= 0:
        errors.append("No balls remaining — the innings is already over.")

    if errors:
        for err in errors:
            st.error(f"⚠️ {err}")
    else:
        # Calculate features
        runs_left = target - score
        wickets_left = 10 - wickets
        crr = score / overs
        rrr = (runs_left * 6) / balls_left

        input_df = pd.DataFrame({
            'batting_team': [batting_team],
            'bowling_team': [bowling_team],
            'city': [selected_city],
            'runs_left': [runs_left],
            'balls_left': [balls_left],
            'wickets_left': [wickets_left],
            'total_runs_x': [target],
            'crr': [crr],
            'rrr': [rrr]
        })

        try:
            result = pipe.predict_proba(input_df)
            loss_prob = result[0][0]
            win_prob = result[0][1]

            # Determine which team is favored
            if win_prob >= loss_prob:
                fav_team = batting_team
                fav_prob = win_prob
                other_team = bowling_team
                other_prob = loss_prob
            else:
                fav_team = bowling_team
                fav_prob = loss_prob
                other_team = batting_team
                other_prob = win_prob

            # Display results
            st.markdown("### 📈 Prediction Results")

            res_col1, res_col2 = st.columns(2)

            with res_col1:
                st.markdown(f"""
                <div class="result-card win">
                    <div class="label">FAVORED</div>
                    <div class="team-name">{fav_team}</div>
                    <div class="probability">{round(fav_prob * 100)}%</div>
                    <div class="label">Win Probability</div>
                </div>
                """, unsafe_allow_html=True)

            with res_col2:
                st.markdown(f"""
                <div class="result-card lose">
                    <div class="label">UNDERDOG</div>
                    <div class="team-name">{other_team}</div>
                    <div class="probability">{round(other_prob * 100)}%</div>
                    <div class="label">Win Probability</div>
                </div>
                """, unsafe_allow_html=True)

            # Match summary
            st.markdown(f"""
            <div class="info-box">
                <strong>Match Summary:</strong><br>
                📍 {selected_city} &nbsp;|&nbsp;
                🎯 Target: {target} &nbsp;|&nbsp;
                🏏 Score: {score}/{wickets} ({overs} ov) &nbsp;|&nbsp;
                📊 CRR: {crr:.2f} &nbsp;|&nbsp;
                📈 RRR: {rrr:.2f} &nbsp;|&nbsp;
                🏐 Balls Left: {balls_left} &nbsp;|&nbsp;
                🏃 Runs Needed: {runs_left}
            </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"❌ Prediction failed: {str(e)}")
            st.info("This might happen if the model was trained with different feature names or versions.")

# --- Footer ---
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #95a5a6; font-size: 0.85rem; padding: 1rem 0;">
    🏏 IPL Win Predictor | Built with Streamlit & Scikit-Learn<br>
    Trained on historical IPL match data
</div>
""", unsafe_allow_html=True)
