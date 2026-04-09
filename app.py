"""
ICC Men's World Cup 2023 — Match Winner Predictor
Streamlit Web Application
"""
import streamlit as st
import pandas as pd
import numpy as np
import pickle, os

# ── PAGE CONFIG ─────────────────────────────────────────────
st.set_page_config(page_title="Match Winner Predictor", page_icon="🏏",
                   layout="wide", initial_sidebar_state="expanded")

# ── CUSTOM CSS ──────────────────────────────────────────────
st.markdown("""
<style>
.stApp{background:linear-gradient(135deg,#0f2027,#203a43,#2c5364)}
.main-card{background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.15);
 border-radius:16px;padding:2rem;backdrop-filter:blur(10px);margin-bottom:1.5rem}
.result-card{background:linear-gradient(135deg,#1a472a,#2d6a4f);border:2px solid #52b788;
 border-radius:16px;padding:2rem;text-align:center;margin-top:1rem}
.winner-text{font-size:2.5rem;font-weight:800;color:#fff;text-shadow:0 0 20px rgba(82,183,136,.8)}
.prob-text{font-size:1.3rem;color:#b7e4c7;margin-top:.5rem}
section[data-testid="stSidebar"]{background:rgba(15,32,39,.95)!important;
 border-right:1px solid rgba(255,255,255,.1)}
.stButton>button{background:linear-gradient(135deg,#52b788,#1b4332)!important;
 color:#fff!important;border:none!important;border-radius:12px!important;
 font-size:1.1rem!important;font-weight:700!important;padding:.75rem 2rem!important;
 width:100%!important;box-shadow:0 4px 15px rgba(82,183,136,.4)!important}
h1,h2,h3{color:#fff!important} p,li{color:#d8f3dc!important}
.stSelectbox label{color:#b7e4c7!important;font-weight:600}
.stProgress>div>div{background:linear-gradient(90deg,#52b788,#95d5b2)!important}

      /* 🔥 FORCE FIX DROPDOWN BACKGROUND */
div[data-baseweb="popover"],
div[data-baseweb="popover"] * {
    background-color: #081c15 !important;
    color: white !important;
}

/* Fix list container */
div[role="listbox"] {
    background-color: #081c15 !important;
}

/* Fix each option */
div[role="option"] {
    background-color: #081c15 !important;
    color: white !important;
}

/* Hover */
div[role="option"]:hover {
    background-color: #2d6a4f !important;
}

/* Selected item */
div[aria-selected="true"] {
    background-color: #52b788 !important;
    color: black !important;
}
</style>
""", unsafe_allow_html=True)

# ── CONSTANTS ───────────────────────────────────────────────
ICC_TEAMS = ["Afghanistan","Australia","Bangladesh","England","India",
             "Netherlands","New Zealand","Pakistan","South Africa","Sri Lanka"]
ICC_VENUES = [
    "Narendra Modi Stadium, Ahmedabad","Wankhede Stadium, Mumbai",
    "Eden Gardens, Kolkata","M. Chinnaswamy Stadium, Bengaluru",
    "Punjab Cricket Association Stadium, Mohali",
    "Rajiv Gandhi International Stadium, Hyderabad",
    "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow",
    "Himachal Pradesh Cricket Association Stadium, Dharamsala",
    "MA Chidambaram Stadium, Chennai","Maharashtra Cricket Association Stadium, Pune",
]
TEAM_STRENGTH = {
    "India":14.5,"Australia":13.2,"South Africa":12.8,"New Zealand":11.5,
    "Pakistan":10.8,"England":10.2,"Afghanistan":8.5,
    "Bangladesh":8.0,"Sri Lanka":7.5,"Netherlands":4.0,
}
CATEGORICAL_FEATURES = ['team1','team2','toss_winner','venue']
NUMERICAL_FEATURES   = ['team1_strength','team2_strength','strength_diff',
                         'toss_winner_is_team1','bat_first',
                         'batting_first_is_team1','total_match_runs','venue_team1_winrate']

# ── LOAD ARTIFACTS ──────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    base = os.path.dirname(__file__)
    mp = os.path.join(base,'..','models','model.pkl')
    ep = os.path.join(base,'..','models','encoders.pkl')
    model, enc = None, None
    if os.path.exists(mp):
        with open(mp,'rb') as f: model = pickle.load(f)
    if os.path.exists(ep):
        with open(ep,'rb') as f: enc = pickle.load(f)
    return model, enc

model, encoders = load_artifacts()

# ── PREDICTION ──────────────────────────────────────────────
def predict_winner(team1, team2, toss_winner, toss_decision, venue):
    t1 = str(team1).strip().title()
    t2 = str(team2).strip().title()
    tw = str(toss_winner).strip().title()
    td = str(toss_decision).strip().lower()

    if model is not None and encoders is not None:
        def safe_enc(key, val):
            if key not in encoders: return 0
            cls = list(encoders[key].classes_)
            return int(encoders[key].transform([val])[0]) if val in cls else 0

        t1e = safe_enc('team1', t1); t2e = safe_enc('team2', t2)
        twe = safe_enc('toss_winner', tw); ve  = safe_enc('venue', venue)
        s1  = TEAM_STRENGTH.get(t1,5.); s2 = TEAM_STRENGTH.get(t2,5.)
        sd  = s1-s2; twt1 = 1 if tw==t1 else 0; bf = 1 if td=='bat' else 0
        bft1 = 1 if (td=='bat' and tw==t1) or (td=='field' and tw==t2) else 0
        num = encoders['scaler'].transform([[s1,s2,sd,twt1,bf,bft1,300,0.5]])[0]
        cat = dict(zip(CATEGORICAL_FEATURES,[t1e,t2e,twe,ve]))
        num_d= dict(zip(NUMERICAL_FEATURES, num))
        fo = encoders.get('feature_order', CATEGORICAL_FEATURES+NUMERICAL_FEATURES)
        row = {**cat,**num_d}
        Xi  = pd.DataFrame([[row.get(f,0) for f in fo]], columns=fo)
        pred = model.predict(Xi)[0]; prob = model.predict_proba(Xi)[0]
        winner = t1 if pred==1 else t2
        t1p = float(prob[1])*100; t2p = float(prob[0])*100
        wp  = prob[1] if pred==1 else prob[0]
    else:
        s1 = TEAM_STRENGTH.get(t1,5.); s2 = TEAM_STRENGTH.get(t2,5.)
        bonus = 0.5 if tw==t1 else -0.5
        bat_b = 0.3 if td=='bat' and tw==t1 else 0
        total1= s1+bonus+bat_b; total2=s2
        t1p = total1/(total1+total2)*100; t2p=100-t1p
        winner= t1 if t1p>50 else t2; wp=max(t1p,t2p)/100

    return {
        'predicted_winner': winner,
        'loser': t2 if winner==t1 else t1,
        'team1_prob': round(t1p,1), 'team2_prob': round(t2p,1),
        'win_prob': round(float(wp)*100,1),
        'confidence': 'High 🔥' if wp>.70 else 'Medium ⚡' if wp>.55 else 'Low 🎲'
    }

# ── HEADER ──────────────────────────────────────────────────
c1,c2 = st.columns([1,6])
with c1: st.markdown("<div style='font-size:4rem;text-align:center;margin-top:.5rem'>🏏</div>",unsafe_allow_html=True)
with c2: st.markdown("<h1 style='margin-bottom:0;font-size:2.4rem'>ICC Men's World Cup 2023</h1><p style='color:#95d5b2;font-size:1.1rem;margin-top:0'>🤖 AI Match Winner Prediction · Logistic Regression · Random Forest · XGBoost</p>",unsafe_allow_html=True)
st.markdown("<hr style='border-color:rgba(255,255,255,.1)'>",unsafe_allow_html=True)

if model:
    st.success("✅ Model Loaded Successfully")

# ── SIDEBAR ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown("<div style='text-align:center;padding:1rem 0'><div style='font-size:3rem'>🏆</div><h2 style='color:#52b788;margin:0'>Match Setup</h2><p style='color:#95d5b2;font-size:.85rem'>Fill all details below</p></div><hr style='border-color:rgba(255,255,255,.1)'>",unsafe_allow_html=True)
    st.markdown("### 🏏 Teams")
    team1 = st.selectbox("🔵 Team 1", ICC_TEAMS, index=4)
    team2 = st.selectbox("🔴 Team 2", [t for t in ICC_TEAMS if t!=team1])
    st.markdown("---")
    st.markdown("### 🎲 Toss")
    toss_winner   = st.selectbox("🏅 Toss Winner", [team1, team2])
    toss_decision = st.radio("📋 Decision", ["bat","field"],
                              format_func=lambda x: "🏏 Bat First" if x=="bat" else "🏟️ Field First")
    st.markdown("---")
    st.markdown("### 🏟️ Venue")
    venue = st.selectbox("📍 Venue", ICC_VENUES)
    st.markdown("---")
    predict_btn = st.button("🔮 Predict Winner!", use_container_width=True)
    st.markdown("<hr style='border-color:rgba(255,255,255,.1)'><div style='text-align:center;color:#52b788;font-size:.8rem'>Models: LR · RF · XGBoost<br>Dataset: ICC WC 2023</div>",unsafe_allow_html=True)

# ── MAIN CARDS ───────────────────────────────────────────────
lc, rc = st.columns([3,2])
with lc:
    st.markdown(f"""<div class='main-card'>
    <h3 style='color:#95d5b2;margin-top:0'>📋 Match Summary</h3>
    <table style='width:100%;color:#d8f3dc;border-collapse:collapse'>
    <tr style='border-bottom:1px solid rgba(255,255,255,.1)'><td style='padding:8px 0;color:#95d5b2;width:40%'>🔵 Team 1</td><td style='font-weight:700'>{team1}</td></tr>
    <tr style='border-bottom:1px solid rgba(255,255,255,.1)'><td style='padding:8px 0;color:#95d5b2'>🔴 Team 2</td><td style='font-weight:700'>{team2}</td></tr>
    <tr style='border-bottom:1px solid rgba(255,255,255,.1)'><td style='padding:8px 0;color:#95d5b2'>🎲 Toss Winner</td><td>{toss_winner}</td></tr>
    <tr style='border-bottom:1px solid rgba(255,255,255,.1)'><td style='padding:8px 0;color:#95d5b2'>📋 Decision</td><td>{'🏏 Bat First' if toss_decision=='bat' else '🏟️ Field First'}</td></tr>
    <tr><td style='padding:8px 0;color:#95d5b2'>🏟️ Venue</td><td>{venue.split(',')[0]}</td></tr>
    </table></div>""",unsafe_allow_html=True)

    s1=TEAM_STRENGTH.get(team1,5.); s2=TEAM_STRENGTH.get(team2,5.)
    mx=max(s1,s2)+1
    st.markdown("<div class='main-card'><h3 style='color:#95d5b2;margin-top:0'>💪 Team Strength</h3>",unsafe_allow_html=True)
    tc1,tc2=st.columns(2)
    with tc1:
        st.markdown(f"**🔵 {team1}**"); st.progress(s1/mx)
        st.markdown(f"<p style='text-align:center;font-size:1.5rem;font-weight:800;color:#52b788'>{s1}</p>",unsafe_allow_html=True)
    with tc2:
        st.markdown(f"**🔴 {team2}**"); st.progress(s2/mx)
        st.markdown(f"<p style='text-align:center;font-size:1.5rem;font-weight:800;color:#e74c3c'>{s2}</p>",unsafe_allow_html=True)
    st.markdown("</div>",unsafe_allow_html=True)

with rc:
    st.markdown("""<div class='main-card'><h3 style='color:#95d5b2;margin-top:0'>📊 Tournament Stats</h3>
    <div style='display:grid;grid-template-columns:1fr 1fr;gap:1rem'>
    <div style='background:rgba(82,183,136,.15);border-radius:10px;padding:1rem;text-align:center'><div style='font-size:1.8rem;font-weight:800;color:#52b788'>48</div><div style='color:#95d5b2;font-size:.85rem'>Matches</div></div>
    <div style='background:rgba(82,183,136,.15);border-radius:10px;padding:1rem;text-align:center'><div style='font-size:1.8rem;font-weight:800;color:#52b788'>10</div><div style='color:#95d5b2;font-size:.85rem'>Teams</div></div>
    <div style='background:rgba(82,183,136,.15);border-radius:10px;padding:1rem;text-align:center'><div style='font-size:1.8rem;font-weight:800;color:#52b788'>10</div><div style='color:#95d5b2;font-size:.85rem'>Venues</div></div>
    <div style='background:rgba(82,183,136,.15);border-radius:10px;padding:1rem;text-align:center'><div style='font-size:1.8rem;font-weight:800;color:#f4d03f'>🏆</div><div style='color:#95d5b2;font-size:.85rem'>India Won</div></div>
    </div></div>""",unsafe_allow_html=True)

    st.markdown("""<div class='main-card'><h3 style='color:#95d5b2;margin-top:0'>🤖 ML Models</h3>
    <div style='color:#d8f3dc'>
    <div style='padding:8px 0;border-bottom:1px solid rgba(255,255,255,.1)'>📈 <b>Logistic Regression</b><br><small style='color:#95d5b2'>Fast, interpretable</small></div>
    <div style='padding:8px 0;border-bottom:1px solid rgba(255,255,255,.1)'>🌲 <b>Random Forest</b><br><small style='color:#95d5b2'>Ensemble, stable</small></div>
    <div style='padding:8px 0'>⚡ <b>XGBoost</b><br><small style='color:#95d5b2'>Best accuracy</small></div>
    </div></div>""",unsafe_allow_html=True)

# ── RESULT ──────────────────────────────────────────────────
if predict_btn:
    if team1==team2:
        st.error("❌ Team 1 and Team 2 cannot be the same!")
    else:
        with st.spinner("🔮 Running ML prediction..."):
            res = predict_winner(team1,team2,toss_winner,toss_decision,venue)

        winner=res['predicted_winner']; t1p=res['team1_prob']
        t2p=res['team2_prob']; wp=res['win_prob']; conf=res['confidence']

        st.markdown("<hr style='border-color:rgba(255,255,255,.15)'>",unsafe_allow_html=True)
        st.markdown(f"""<div class='result-card'>
        <div style='font-size:1rem;color:#95d5b2;letter-spacing:2px;text-transform:uppercase;margin-bottom:.5rem'>🏆 PREDICTED WINNER</div>
        <div class='winner-text'>🎉 {winner}</div>
        <div class='prob-text'>Winning Probability: {wp}%</div>
        <div style='margin-top:1rem;display:inline-block;background:rgba(255,255,255,.1);border-radius:20px;padding:6px 20px;color:#b7e4c7;font-size:.9rem'>Confidence: {conf}</div>
        </div>""",unsafe_allow_html=True)

        st.markdown("<br>",unsafe_allow_html=True)
        r1,r2=st.columns(2)
        with r1:
            st.markdown(f"#### 🔵 {team1}"); st.progress(t1p/100)
            st.markdown(f"<h2 style='text-align:center;color:#52b788'>{t1p}%</h2>",unsafe_allow_html=True)
        with r2:
            st.markdown(f"#### 🔴 {team2}"); st.progress(t2p/100)
            st.markdown(f"<h2 style='text-align:center;color:#e74c3c'>{t2p}%</h2>",unsafe_allow_html=True)

        stronger = team1 if TEAM_STRENGTH.get(team1,5)>=TEAM_STRENGTH.get(team2,5) else team2
        st.markdown(f"""<div class='main-card' style='margin-top:1rem'>
        <h3 style='color:#95d5b2;margin-top:0'>🔍 Key Factors</h3>
        <div style='display:grid;grid-template-columns:1fr 1fr 1fr;gap:1rem;color:#d8f3dc'>
        <div style='background:rgba(82,183,136,.1);border-radius:10px;padding:1rem;text-align:center'><div style='font-size:1.5rem'>💪</div><div style='font-weight:700;margin:4px 0'>Stronger Team</div><div style='color:#52b788'>{stronger}</div></div>
        <div style='background:rgba(82,183,136,.1);border-radius:10px;padding:1rem;text-align:center'><div style='font-size:1.5rem'>🎲</div><div style='font-weight:700;margin:4px 0'>Toss Winner</div><div style='color:#52b788'>{toss_winner}</div></div>
        <div style='background:rgba(82,183,136,.1);border-radius:10px;padding:1rem;text-align:center'><div style='font-size:1.5rem'>🏏</div><div style='font-weight:700;margin:4px 0'>Decision</div><div style='color:#52b788'>{'Bat' if toss_decision=='bat' else 'Field'} First</div></div>
        </div></div>""",unsafe_allow_html=True)

        msg = (f"🔥 **Dominant Win Expected!** {winner} looks very strong." if wp>=75
               else f"⚡ **Comfortable Win Predicted.** {winner} has the edge." if wp>=60
               else "🎲 **Close Contest! Either team can win on the day.**")
        st.info(msg)

# ── FOOTER ──────────────────────────────────────────────────
st.markdown("<hr style='border-color:rgba(255,255,255,.1);margin-top:3rem'><div style='text-align:center;color:rgba(255,255,255,.4);font-size:.85rem;padding:1rem'>🏏 ICC Men's World Cup 2023 — ML Prediction App &nbsp;|&nbsp; Python · Scikit-learn · XGBoost · Streamlit &nbsp;|&nbsp; Portfolio Project</div>",unsafe_allow_html=True)
