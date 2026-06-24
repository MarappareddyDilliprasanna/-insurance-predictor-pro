import streamlit as st
import pandas as pd
import pickle
import sqlite3
from datetime import datetime
import plotly.express as px

st.set_page_config(
    page_title="Insurance AI Predictor",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CUSTOM CSS ====================
st.markdown("""
<style>
   .main-header {
        font-size: 3rem!important;
        color: #1f77b4;
        text-align: center;
        font-weight: 700;
        margin-bottom: 1rem;
    }
   .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem;
        font-size: 1.1rem;
        font-weight: 600;
        border-radius: 10px;
    }
   .stButton>button:hover {
        background: linear-gradient(90deg, #764ba2 0%, #667eea 100%);
    }
    div[data-testid="metric-container"] {
        background-color: #f0f2f6;
        border: 1px solid #cccccc;
        padding: 5% 5% 5% 10%;
        border-radius: 10px;
        color: #0e1117;
    }
</style>
""", unsafe_allow_html=True)

# ==================== DATABASE ====================
def init_db():
    conn = sqlite3.connect('database_new.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS predictions
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  datetime TEXT, age INTEGER, sex TEXT, bmi REAL,
                  children INTEGER, smoker TEXT, region TEXT, cost REAL)''')
    conn.commit()
    conn.close()
init_db()

# ==================== LOAD MODEL ====================
@st.cache_resource
def load_files():
    with open('insurance_model_v2.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('encoders_v2.pkl', 'rb') as f:
        encoders = pickle.load(f)
    return model, encoders

model, encoders = load_files()

# ==================== SIDEBAR ====================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2965/2965300.png", width=100)
    st.title("Insurance AI")
    st.info("ML-powered cost prediction with database logging")
    st.markdown("---")
    st.caption("Made with Streamlit + SQLite")

# ==================== HEADER ====================
st.markdown('<p class="main-header">💎 Insurance Cost Predictor Pro</p>', unsafe_allow_html=True)
st.markdown("<p style='text-align: center; font-size: 1.2rem;'>Enter your details and get AI-powered insurance cost instantly</p>", unsafe_allow_html=True)

# ==================== TABS ====================
tab1, tab2, tab3 = st.tabs(["📊 **Predict**", "📈 **Analytics**", "🗃️ **Database**"])

# ==================== TAB 1: PREDICT ====================
with tab1:
    col1, col2 = st.columns([2, 1])

    with col1:
        with st.container(border=True):
            st.subheader("Enter Your Details")
            c1, c2 = st.columns(2)
            with c1:
                age = st.slider("🎂 Age", 18, 64, 30)
                bmi = st.number_input("⚖️ BMI", 15.0, 50.0, 25.0, step=0.1)
                children = st.selectbox("👶 Children", [0,1,2,3,4,5])
            with c2:
                sex = st.selectbox("⚧️ Gender", ["male", "female"])
                smoker = st.selectbox("🚬 Smoker", ["no", "yes"])
                region = st.selectbox("📍 Region", ["northeast", "northwest", "southeast", "southwest"])

    with col2:
        st.subheader("Prediction")
        if st.button("🔮 Calculate Cost", type="primary"):
            sex_enc = encoders['sex'].transform([sex])[0]
            smoker_enc = encoders['smoker'].transform([smoker])[0]
            region_enc = encoders['region'].transform([region])[0]
            input_data = [[age, sex_enc, bmi, children, smoker_enc, region_enc]]
            pred_cost = model.predict(input_data)[0]

            st.metric("Predicted Annual Cost", f"${round(pred_cost, 2)}", f"${round(pred_cost/12, 2)} /month")
            st.balloons()

            # Save DB
            conn = sqlite3.connect('database_new.db')
            c = conn.cursor()
            c.execute("""INSERT INTO predictions (datetime, age, sex, bmi, children, smoker, region, cost)
                         VALUES (?,?,?,?,?,?,?,?)""",
                      (datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                       age, sex, bmi, children, smoker, region, round(pred_cost, 2)))
            conn.commit()
            conn.close()
            st.success("Saved to database!")
        else:
            st.info("Click button to predict")

# ==================== TAB 2: ANALYTICS ====================
with tab2:
    conn = sqlite3.connect('database_new.db')
    df = pd.read_sql_query("SELECT * FROM predictions", conn)
    conn.close()

    if len(df) > 2:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Predictions", len(df))
        col2.metric("Average Cost", f"${round(df['cost'].mean(), 0)}")
        col3.metric("Smokers %", f"{round(len(df[df['smoker']=='yes'])/len(df)*100, 1)}%")
        col4.metric("Avg BMI", round(df['bmi'].mean(), 1))

        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(df, x='cost', nbins=20, title='Cost Distribution')
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig2 = px.box(df, x='smoker', y='cost', title='Smoker vs Non-Smoker Cost')
            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.warning("Make at least 3 predictions to see analytics")

# ==================== TAB 3: DATABASE ====================
with tab3:
    conn = sqlite3.connect('database_new.db')
    df = pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC", conn)
    conn.close()

    if len(df) > 0:
        st.dataframe(df, use_container_width=True, height=400)
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download CSV", csv, "predictions.csv", "text/csv")
    else:
        st.info("Database is empty. Go to Predict tab first.")