# ==========================
# FULL IDS APP (NSL-KDD TRAINING + DASHBOARD + REASONS & PREVENTION)
# ==========================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime
import sqlite3
from pathlib import Path
import joblib
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

# ---------------- CONFIG ----------------
st.set_page_config(page_title="AI IDS", layout="wide")

# ---------------- UI STYLE ----------------
st.markdown("""
<style>
.stApp {background: linear-gradient(135deg,#020617,#0f172a); color:white;}
h1 {text-align:center; color:#22c55e;}
p {text-align:center; color:#94a3b8;}
.card {background:#111827;padding:20px;border-radius:15px;box-shadow:0 0 25px rgba(0,255,150,0.15);margin-bottom:20px;}
.stButton>button {
    width:100%;
    background:linear-gradient(90deg,#22c55e,#06b6d4);
    color:#ffffff;
    font-weight:bold;
    border-radius:10px;
    padding:12px;
    font-size:16px;
}
input, .stNumberInput input {background:#1f2937 !important;color:white !important;border-radius:8px;}
section[data-testid="stSidebar"] {background-color:#020617;}
</style>
""", unsafe_allow_html=True)

# ---------------- PATHS ----------------
DB_PATH = Path("ids_logs.db")
MODEL_PATH = Path("ids_model.pkl")
SCALER_PATH = Path("scaler.pkl")
DATA_PATH = "KDDTrain+.txt"

FEATURE_NAMES = [
    "duration","src_bytes","dst_bytes","protocol",
    "count","srv_serror_rate","rerror_rate",
    "same_srv_rate","diff_srv_rate","dst_host_count"
]

CLASS_NAMES = ["Normal","DoS","Probe","R2L","U2R"]

# ---------------- DB ----------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("CREATE TABLE IF NOT EXISTS logs (time TEXT, prediction TEXT, confidence REAL)")
    conn.close()

def log_detection(pred, conf):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("INSERT INTO logs VALUES (?,?,?)",(datetime.now().isoformat(), pred, conf))
    conn.commit()
    conn.close()

def get_logs():
    return pd.read_sql("SELECT * FROM logs", sqlite3.connect(DB_PATH))

# ---------------- LOAD DATA ----------------
def load_dataset():
    columns = [
        "duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment",
        "urgent","hot","num_failed_logins","logged_in","num_compromised","root_shell","su_attempted",
        "num_root","num_file_creations","num_shells","num_access_files","num_outbound_cmds",
        "is_host_login","is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
        "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate","srv_diff_host_rate",
        "dst_host_count","dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate",
        "dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"
    ]

    df = pd.read_csv(DATA_PATH, names=columns)

    protocol_map = {"tcp":0, "udp":1, "icmp":2}
    df["protocol"] = df["protocol_type"].map(protocol_map)

    def map_attack(label):
        if label == "normal": return 0
        elif label in ["neptune","smurf","back","teardrop","pod","land"]: return 1
        elif label in ["satan","ipsweep","nmap","portsweep"]: return 2
        elif label in ["guess_passwd","ftp_write","imap","phf","multihop","warezmaster","warezclient"]: return 3
        else: return 4

    df["target"] = df["label"].apply(map_attack)

    X = df[FEATURE_NAMES].values
    y = df["target"].values
    return X, y

# ---------------- MODEL ----------------
def train_model():
    X, y = load_dataset()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestClassifier(n_estimators=500, class_weight='balanced')
    model.fit(X_scaled, y)

    preds = model.predict(X_scaled)
    acc = accuracy_score(y, preds)
    cm = confusion_matrix(y, preds)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    return model, scaler, acc, cm


def load_model():
    return joblib.load(MODEL_PATH), joblib.load(SCALER_PATH)


def predict(model, scaler, features):
    scaled = scaler.transform([features])
    pred = model.predict(scaled)[0]
    prob = model.predict_proba(scaled)[0]
    return CLASS_NAMES[pred], float(np.max(prob))

# ---------------- RULES ----------------
def rule_override(pred, f):
    if f["count"] > 100 and f["srv_serror_rate"] > 0.8 and f["rerror_rate"] > 0.8:
        return "DoS"
    if f["diff_srv_rate"] > 0.7 and f["same_srv_rate"] < 0.4:
        return "Probe"
    if f["dst_host_count"] > 90 and f["diff_srv_rate"] > 0.6:
        return "Probe"
    if f["rerror_rate"] > 0.5 and f["count"] < 60 and f["src_bytes"] < 100:
        return "R2L"
    if f["src_bytes"] > 900 and f["count"] < 10 and f["same_srv_rate"] > 0.8:
        return "U2R"
    return pred

# ---------------- REASONS ----------------
def get_reasons(pred, f):
    reasons = {
        "DoS": [
            "Very high request count indicates traffic flooding",
            "High server error rate suggests service overload",
            "Repeated requests to same service"
        ],
        "Probe": [
            "High diff_srv_rate shows scanning multiple services",
            "Low same_srv_rate indicates distributed probing"
        ],
        "R2L": [
            "High login failure rate detected",
            "Low data transfer suggests unauthorized access attempts"
        ],
        "U2R": [
            "High source bytes with low session count",
            "Possible privilege escalation behavior"
        ],
        "Normal": ["Traffic behavior is within safe limits"]
    }
    return reasons[pred]

# ---------------- PREVENTION ----------------
def get_prevention(pred):
    prevention = {
        "DoS": [
            "Enable rate limiting on servers",
            "Use firewall rules to block suspicious IPs",
            "Deploy load balancers to distribute traffic"
        ],
        "Probe": [
            "Close unused ports",
            "Use intrusion detection systems",
            "Monitor unusual scanning patterns"
        ],
        "R2L": [
            "Enable multi-factor authentication",
            "Use strong passwords",
            "Limit login attempts"
        ],
        "U2R": [
            "Apply security patches regularly",
            "Restrict root privileges",
            "Monitor system calls"
        ],
        "Normal": ["No action required"]
    }
    return prevention[pred]

# ---------------- INIT ----------------
init_db()

# ---------------- SIDEBAR ----------------
st.sidebar.title("🧭 Control Panel")
mode = st.sidebar.radio("Select Mode", ["Train Model","Analyze","Dashboard"])

# ---------------- HEADER ----------------
st.markdown("""
<h1>🛡️ AI-Powered IDS</h1>
<p>Full NSL-KDD Integrated Cyber Security System</p>
""", unsafe_allow_html=True)

# ---------------- TRAIN ----------------
if mode == "Train Model":
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("⚙️ Train Model (NSL-KDD)")

    if st.button("🚀 Train Now"):
        with st.spinner("Training model..."):
            model, scaler, acc, cm = train_model()
            time.sleep(1)

        st.success(f"✅ Training Complete | Accuracy: {round(acc*100,2)}%")
        st.subheader("Confusion Matrix")
        st.write(cm)

    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- ANALYZE ----------------
elif mode == "Analyze":
    model, scaler = load_model()

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("🔍 Analyze Traffic")

    col1,col2 = st.columns(2)

    with col1:
        duration = st.number_input("Duration",value=300.0)
        src = st.number_input("Src Bytes",value=100.0)
        dst = st.number_input("Dst Bytes",value=20.0)
        protocol = st.selectbox("Protocol",[0,1,2],format_func=lambda x:["TCP","UDP","ICMP"][x])
        count = st.number_input("Count",value=150.0)

    with col2:
        srv_err = st.slider("Srv Error Rate",0.0,1.0,0.9)
        rerr = st.slider("Rerror Rate",0.0,1.0,0.9)
        same = st.slider("Same Srv Rate",0.0,1.0,0.9)
        diff = st.slider("Diff Srv Rate",0.0,1.0,0.05)
        dst_host = st.number_input("Dst Host Count",value=80.0)

    if st.button("🚀 Analyze Traffic"):
        with st.spinner("Analyzing..."):
            time.sleep(1)

        features = [duration,src,dst,protocol,count,srv_err,rerr,same,diff,dst_host]
        pred, conf = predict(model, scaler, features)
        f = dict(zip(FEATURE_NAMES, features))
        pred = rule_override(pred, f)

        log_detection(pred, conf)

        if pred == "Normal":
            st.success(f"✅ Normal")
        else:
            st.error(f"🚨 Attack: {pred}")

        st.info(f"Confidence: {round(conf*100,2)}%")

        st.subheader("🔍 Possible Reasons")
        for r in get_reasons(pred, f):
            st.write("•", r)

        st.subheader("🛡️ Prevention Techniques")
        for p in get_prevention(pred):
            st.write("•", p)

    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- DASHBOARD ----------------
else:
    df = get_logs()

    if len(df)>0:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.plotly_chart(px.histogram(df,x="prediction"))
        st.plotly_chart(px.line(df,y="confidence"))
        st.dataframe(df)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("No logs yet")

# ==========================
# PUT KDDTrain+.txt IN FOLDER
# RUN: streamlit run ids_app.py
# ==========================
