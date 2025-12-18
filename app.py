import streamlit as st
import pandas as pd
import joblib
import shap
import altair as alt
import numpy as np



# --------------------
# 1. Load Model Pipelines
# --------------------
@st.cache_resource
def load_models():
    # Ensure these files are in the same directory as this script
    dep = joblib.load("depression_model_pipeline.pkl")
    anx = joblib.load("anxiety_model_pipeline.pkl")
    return dep, anx

try:
    dep_pipeline, anx_pipeline = load_models()
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

# --------------------
# 2. Configuration & UI Setup
# --------------------
st.set_page_config(page_title="Adolescent Mental Health Risk Demo", layout="wide")



st.title("Adolescent Mental Health Risk Screening")

st.info("""
###### 🛡️ Research & Academic Demonstration
This tool is a **proof-of-concept** for adolescent mental health screening in Kenya. 
It is intended for educational purposes and is **not a clinical diagnostic instrument.**
""")



# --- Friendly Names for User Interface ---
FRIENDLY_NAMES = {
    "Age": "Your Age",
    "Form": "Year of Study",
    "Percieved_Academic_Abilities": "Feelings About School Performance",
    "Gender": "Gender Identity",
    "Parents_Home": "Family Support at Home",
    "Fathers_Education": "Father's Education Level",
    "Mothers_Education": "Mother's Education Level",
    "Co_Curricular": "Club/Activity Involvement",
    "Sports": "Physical Activity/Sports"
}
USER_INTERACTED_FEATURES = list(FRIENDLY_NAMES.keys())

# --------------------
# 3. Helper Functions
# --------------------
def get_feature_names_from_column_transformer(ct):
    feature_names = []
    for name, transformer, columns in ct.transformers_:
        if name == "remainder" and transformer == "drop":
            continue
        if hasattr(transformer, "get_feature_names_out"):
            try:
                names = transformer.get_feature_names_out(columns)
                feature_names.extend(names)
            except:
                feature_names.extend(columns)
        else:
            feature_names.extend(columns if isinstance(columns, list) else [columns])
    return feature_names

def shap_bar_chart(pipeline, input_df, model_label="Depression"):
    preprocessor = pipeline.named_steps['preprocess']
    model = pipeline.steps[-1][1] 
    
    # Transform input
    X_transformed = preprocessor.transform(input_df)
    
    # SHAP Calculation
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_transformed)
    
    # FIX: Force SHAP values to be 1D to prevent ValueError
    if isinstance(shap_values, list):
        # Pick class 1 (High Risk) and flatten
        shap_vals = np.array(shap_values[1]).flatten()
    else:
        shap_vals = np.array(shap_values).flatten()

    # Get Feature Names
    raw_feature_names = get_feature_names_from_column_transformer(preprocessor)
    
    # Create DataFrame with flattened values
    shap_df = pd.DataFrame({
        "raw_feature": raw_feature_names, 
        "shap_value": shap_vals[:len(raw_feature_names)] # Ensure length match
    })
    
    # Filter for user-facing features and rename
    shap_df['clean_name'] = shap_df['raw_feature'].apply(lambda x: x.split('__')[-1])
    shap_df = shap_df[shap_df['clean_name'].isin(USER_INTERACTED_FEATURES)].copy()
    shap_df['display_name'] = shap_df['clean_name'].map(FRIENDLY_NAMES)

    # Sort and take top 7
    shap_df = shap_df.assign(abs_val=shap_df['shap_value'].abs()).sort_values('abs_val', ascending=False).head(7)


    # Visualization 
    chart = alt.Chart(shap_df).mark_bar(cornerRadiusEnd=4).encode(
        # Set axis=None to remove the numbers and the title from the bottom
        x=alt.X('shap_value:Q', axis=None), 
        y=alt.Y('display_name:N', sort='-x', title=None),
        color=alt.condition(
            alt.datum.shap_value > 0,
            alt.value("#ef553b"), # Soft Coral (Risk)
            alt.value("#45b08c")  # Sage Green (Protective)
        ),
        tooltip=['display_name']
    ).properties(
        height=250, 
        title=f"Key Factors Influencing {model_label} Result"
    ).configure_view(
        strokeOpacity=0 # Optional: removes the border box around the chart
    )
    
    st.altair_chart(chart, width="stretch")

# --------------------
# 4. Input Sections
# --------------------
with st.expander("📝 Enter Details", expanded=True):
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age (years)", 12, 19, 15)
        form = st.selectbox("Current School Form", [1, 2, 3, 4])
        gender = st.selectbox("Gender", ["Male", "Female"])

    with col2:
        parents_home = st.selectbox("Living Arrangement", ["Both parents", "One parent", "No parent"])
        father_edu = st.selectbox("Father's Education", ["Not aware", "Primary school", "Secondary school", "University"])
        mother_edu = st.selectbox("Mother's Education", ["Not aware", "Primary school", "Secondary school", "University"])

    with col3:
        paa = st.selectbox("Academic Ability", [1, 2, 3, 4, 5], 
                           format_func=lambda x: {1:"Very low", 2:"Low", 3:"Average", 4:"High", 5:"Very high"}[x])
        co_curricular = st.selectbox("Club Involvement", ["Not involved at all", "Quite involved", "Extremely involved"])
        sports = st.selectbox("School Sports", ["No", "Yes"])

# Mapping dicts for internal model use
edu_map = {"Not aware": 1, "Primary school": 2, "Secondary school": 3, "University": 4}
parents_map = {"Both parents": 2, "One parent": 1, "No parent": 0}
co_map = {"Not involved at all": 1, "Quite involved": 2, "Extremely involved": 3}
sports_map = {"No": 1, "Yes": 2}
gender_map = {"Male": 1, "Female": 2}


def build_input_df():
    df = pd.DataFrame([{
        "Age": age, "Form": form, "Percieved_Academic_Abilities": paa, "Gender": gender_map[gender],
        "Parents_Home": parents_map[parents_home], "Fathers_Education": edu_map[father_edu],
        "Mothers_Education": edu_map[mother_edu], "Co_Curricular": co_map[co_curricular], "Sports": sports_map[sports]
    }])
    # Hidden defaults to ensure model receives all required features
    defaults = {"Religion": 1, "Boarding_day": "Day", "School_type": "Public", 
                "School_Demographics": "Mixed", "School_County": "Nairobi", "Parents_Dead": 4}
    for col, val in defaults.items(): df[col] = val
    return df

# --------------------
# 5. Prediction Logic & Results
# --------------------
if st.button("Analyze My Responses", type="primary"):
    input_df = build_input_df()

    # Predictions
    dep_prob = dep_pipeline.predict_proba(input_df)[0][1]
    anx_prob = anx_pipeline.predict_proba(input_df)[0][1]

    def get_risk_label(prob):
        if prob > 0.60: return "High Risk", "🔴"
        elif prob > 0.40: return "Moderate Risk", "🟡"
        return "Low Risk", "🟢"

    dep_label, dep_icon = get_risk_label(dep_prob)
    anx_label, anx_icon = get_risk_label(anx_prob)

    st.divider()
    st.subheader("Your Personalized Results")
    
    res_col1, res_col2 = st.columns(2)
    with res_col1:
        st.markdown(f"### {dep_icon} Depression: {dep_label}")
        st.caption(f"Risk Probability: {dep_prob:.0%}")
        shap_bar_chart(dep_pipeline, input_df, "Depression")

    with res_col2:
        st.markdown(f"### {anx_icon} Anxiety: {anx_label}")
        st.caption(f"Risk Probability: {anx_prob:.0%}")
        shap_bar_chart(anx_pipeline, input_df, "Anxiety")

    st.info("""
    **Understanding your results:**
    - **Green bars (pointing left):** These are protective factors in your life that are helping lower your risk.
    - **Red bars (pointing right):** These are factors that are currently contributing to higher risk levels.
    """)

# --------------------
# 6. Help Resources (Sidebar)
# --------------------
st.sidebar.title("🆘 Support Services")
st.sidebar.markdown("""
If you need someone to talk to, reach out to these Kenyan services:
- **Befrienders Kenya:** +254 722 178 177
- **Kenya Red Cross:** 1199 (Toll-Free)
- **Mental 360:** +254 716 360 360
""")