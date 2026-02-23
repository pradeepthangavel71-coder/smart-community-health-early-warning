import streamlit as st
import pandas as pd
import numpy as np
import pydeck as pdk
import folium
from streamlit_folium import st_folium
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler

# ==================================================
# PAGE CONFIG
# ==================================================
st.set_page_config(
    page_title="Smart Community Health Early Warning System",
    layout="wide"
)

# ==================================================
# SAFE GLOBAL STYLE
# ==================================================
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg,#0f2027,#203a43,#2c5364);
    color: #e6f1ff;
}
[data-testid="stMetric"] {
    background: rgba(20,30,40,0.65);
    border-radius: 14px;
}
[data-testid="stMetricValue"] {
    font-size: 28px;
    font-weight: 700;
    color: #00ffd5;
}
.alert-strip {
    padding: 14px;
    background: linear-gradient(90deg,#ff3b3b,#ff0000);
    color: white;
    font-weight: 700;
    text-align: center;
    border-radius: 12px;
}
h1,h2,h3 { color:#00ffd5; }
.footer {
    text-align:center;
    color:#9bb3c9;
    font-size:13px;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# TITLE
# ==================================================
st.markdown("""
<h1 style='text-align:center;'>🚰 Smart Community Health Monitoring & Early Warning</h1>
<center><small>AI‑Driven Preventive Public Health Platform – Coimbatore District</small></center>
<hr>
""", unsafe_allow_html=True)

# ==================================================
# UTIL FUNCTIONS
# ==================================================
def action_engine(risk, severity):
    if risk == "High" and severity > 50000:
        return "🚑 Medical Camp + Chlorination + Emergency Team"
    elif risk == "High":
        return "💧 Chlorination + Public Alert"
    elif risk == "Medium":
        return "🔍 Monitoring + Water Testing"
    else:
        return "✅ Routine Surveillance"

def confidence_score(p):
    return round((p.max() - p.min()) * 100, 1)

def resource_estimator(sev):
    return int(sev//15000)+1, int(sev//10000)+2, int(sev//20000)+1

# ==================================================
# LOAD DATA
# ==================================================
df = pd.read_csv("coimbatore_water_disease.csv")

df = df.rename(columns={
    "Rainfall (mm per year)": "rainfall",
    "Temperature (Â°C)": "temperature",
    "pH Level": "ph",
    "Turbidity (NTU)": "turbidity",
    "Diarrheal Cases per 100,000 people": "diarrheal_cases",
    "Cholera Cases per 100,000 people": "cholera_cases",
    "Typhoid Cases per 100,000 people": "typhoid_cases"
})

FEATURES = [
    "rainfall","temperature","ph","turbidity",
    "diarrheal_cases","cholera_cases","typhoid_cases"
]

# ==================================================
# ENSURE LAT / LON EXISTS (🔥 KEY FIX)
# ==================================================
if "lat" not in df.columns or "lon" not in df.columns:
    np.random.seed(42)
    df["lat"] = 11.0168 + np.random.uniform(-0.03, 0.03, len(df))
    df["lon"] = 76.9558 + np.random.uniform(-0.03, 0.03, len(df))

# ==================================================
# MANUAL SURVEY ENTRY
# ==================================================
st.sidebar.markdown("## 📝 Manual Ward Survey Entry")

with st.sidebar.form("manual_form"):
    ward_name = st.text_input("Ward Name")
    rainfall = st.number_input("Rainfall", 0.0, 5000.0, 2800.0)
    temperature = st.number_input("Temperature", 10.0, 50.0, 31.0)
    ph = st.number_input("pH Level", 4.0, 9.0, 7.1)
    turbidity = st.number_input("Turbidity", 0.0, 20.0, 4.5)
    diarrheal = st.number_input("Diarrheal Cases", 0, 5000, 300)
    cholera = st.number_input("Cholera Cases", 0, 1000, 30)
    typhoid = st.number_input("Typhoid Cases", 0, 1000, 40)
    submitted = st.form_submit_button("➕ Add Ward")

if submitted and ward_name:
    new_row = {
        "Ward_Name": ward_name,
        "rainfall": rainfall,
        "temperature": temperature,
        "ph": ph,
        "turbidity": turbidity,
        "diarrheal_cases": diarrheal,
        "cholera_cases": cholera,
        "typhoid_cases": typhoid,
        "outbreak": 0,
        "lat": 11.0168 + np.random.uniform(-0.02, 0.02),
        "lon": 76.9558 + np.random.uniform(-0.02, 0.02)
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    st.success(f"✅ {ward_name} added")

# ==================================================
# MODEL
# ==================================================
X = df[FEATURES]
y = df["outbreak"]

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X, y)

# ==================================================
# CORE INTELLIGENCE
# ==================================================
probs = model.predict_proba(X)
preds = model.predict(X)

df["Risk_Score"] = probs.max(axis=1) * 100
df["Confidence"] = np.apply_along_axis(confidence_score, 1, probs)
df["Risk_Level"] = pd.Series(preds, index=df.index).map({
    0: "Low", 1: "Medium", 2: "High"
})

df["Severity_Index"] = df["Risk_Score"] * (
    df["diarrheal_cases"] + df["cholera_cases"] + df["typhoid_cases"]
)

scaler = MinMaxScaler()
df[["Risk_Norm","Severity_Norm"]] = scaler.fit_transform(
    df[["Risk_Score","Severity_Index"]]
)
df["Priority_Score"] = (df["Risk_Norm"] + df["Severity_Norm"]) / 2

df["Recommended_Action"] = df.apply(
    lambda r: action_engine(r["Risk_Level"], r["Severity_Index"]), axis=1
)

# ==================================================
# ALERT
# ==================================================
if (df["Risk_Level"]=="High").any():
    st.markdown(
        "<div class='alert-strip'>🚨 CRITICAL WARDS DETECTED – IMMEDIATE ACTION REQUIRED</div>",
        unsafe_allow_html=True
    )

# ==================================================
# KPI
# ==================================================
c1,c2,c3,c4 = st.columns(4)
c1.metric("Total Wards", df["Ward_Name"].nunique())
c2.metric("High Risk Wards", (df["Risk_Level"]=="High").sum())
c3.metric("Avg Confidence %", round(df["Confidence"].mean(),1))
c4.metric("Top Priority Score", round(df["Priority_Score"].max(),2))

# ==================================================
# TABS
# ==================================================
tab1,tab2,tab3,tab4,tab5,tab6 = st.tabs([
    "🚨 Early Warning",
    "🔥 Priority",
    "📊 Ward Analysis",
    "🔮 What‑If",
    "🗺️ Risk Map",
    "🛰️ Satellite Map"
])

# ==================================================
# TAB 1 – EARLY WARNING
# ==================================================
with tab1:
    base = X.iloc[0].values
    future = []
    for d in range(1,8):
        t = base.copy()
        t[0] += d*50
        t[3] += d*0.2
        future.append(t)
    fdf = pd.DataFrame(future, columns=FEATURES)
    drift = round(model.predict_proba(fdf).max(axis=1)[-1]*100 - df["Risk_Score"].iloc[0],1)
    st.metric("7‑Day Risk Drift (%)", drift)

# ==================================================
# TAB 2 – PRIORITY
# ==================================================
with tab2:
    st.dataframe(
        df.sort_values("Priority_Score", ascending=False)
        .head(5)[["Ward_Name","Risk_Level","Priority_Score","Recommended_Action"]],
        use_container_width=True
    )

# ==================================================
# TAB 3 – WARD ANALYSIS
# ==================================================
with tab3:
    w = st.selectbox("Select Ward", df["Ward_Name"].unique())
    st.dataframe(df[df["Ward_Name"]==w][
        ["Risk_Level","Risk_Score","Confidence","Severity_Index","Recommended_Action"]
    ])

# ==================================================
# TAB 4 – WHAT IF
# ==================================================
with tab4:
    rain = st.slider("Rainfall Increase %",0,50,10)
    turb = st.slider("Turbidity Increase %",0,50,10)
    sim = X.iloc[0].copy()
    sim["rainfall"] *= 1+rain/100
    sim["turbidity"] *= 1+turb/100
    st.metric(
        "Simulated Risk Score",
        round(model.predict_proba(pd.DataFrame([sim],columns=FEATURES)).max()*100,1)
    )

# ==================================================
# TAB 5 – RISK MAP (PYDECK)
# ==================================================
with tab5:
    df["color"] = df["Risk_Level"].map({
        "High":[255,0,0,200],
        "Medium":[255,165,0,180],
        "Low":[0,200,0,160]
    })

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=df,
        get_position='[lon, lat]',
        get_color='color',
        get_radius=450,
        pickable=True
    )

    st.pydeck_chart(
        pdk.Deck(
            layers=[layer],
            initial_view_state=pdk.ViewState(
                latitude=11.0168,
                longitude=76.9558,
                zoom=11.4,
                pitch=45
            ),
            tooltip={
                "text":"Ward: {Ward_Name}\nRisk: {Risk_Level}\nAction: {Recommended_Action}"
            }
        ),
        height=600
    )

# ==================================================
# TAB 6 – SATELLITE MAP (NO MAPBOX NEEDED)
# ==================================================
with tab6:
    st.warning("⚠️ Mapbox token not found – using OpenStreetMap")

    m = folium.Map(
        location=[11.0168, 76.9558],
        zoom_start=11,
        tiles="OpenStreetMap"
    )

    for _, row in df.iterrows():
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=6,
            color="red" if row["Risk_Level"]=="High"
            else "orange" if row["Risk_Level"]=="Medium"
            else "green",
            fill=True,
            fill_opacity=0.7,
            popup=f"""
            <b>{row['Ward_Name']}</b><br>
            Risk: {row['Risk_Level']}<br>
            Action: {row['Recommended_Action']}
            """
        ).add_to(m)

    st_folium(m, width=1200, height=600)
    # ==================================================
# 🚨 WHATSAPP ALERT TRIGGER (COPY ONLY – SAFE)
# ==================================================
try:
    high_risk_df = df[df["Risk_Level"] == "High"]
    top_priority_df = df.sort_values(
        "Priority_Score", ascending=False
    ).head(3)

    if len(high_risk_df) > 0:
        msg = "🚨 *SMART HEALTH EARLY WARNING*\n\n"
        msg += f"High Risk Wards: {len(high_risk_df)}\n\n"

        msg += "*🔥 TOP PRIORITY WARDS*\n"
        for _, r in top_priority_df.iterrows():
            msg += (
                f"\n🏘 Ward: {r['Ward_Name']}"
                f"\n⚠️ Risk Level: {r['Risk_Level']}"
                f"\n📊 Risk Score: {round(r['Risk_Score'],1)}"
                f"\n🔥 Priority: {round(r['Priority_Score'],2)}"
                f"\n🛠 Action: {r['Recommended_Action']}\n"
            )

        # 🔔 SEND WHATSAPP
        send_whatsapp_alert(msg)

except Exception as e:
    st.warning("WhatsApp alert skipped")

# ==================================================
# FOOTER
# ==================================================
st.markdown(
    "<hr><div class='footer'>AI Preventive Health Intelligence Platform | Hackathon FINAL</div>",
    unsafe_allow_html=True
)
# ==================================================
# 📲 WHATSAPP ALERT MODULE (FRONTEND – APPEND ONLY)
# ==================================================
from twilio.rest import Client

# 🔐 Twilio Config
TWILIO_SID = "ACb48b05ead5f742668c6eaea1e59404d6"
TWILIO_TOKEN = "88be3ae9cb92d5dd5a61b0c631c853bb"

FROM_WHATSAPP = "whatsapp:+14155238886"   # Twilio sandbox
TO_WHATSAPP = "whatsapp:+916380761250"    # target number

def send_whatsapp_alert(message):
    try:
        client = Client(TWILIO_SID, TWILIO_TOKEN)
        client.messages.create(
            body=message,
            from_=FROM_WHATSAPP,
            to=TO_WHATSAPP
        )
        st.success("📲 WhatsApp alert sent")
    except Exception as e:
        st.error(f"WhatsApp failed: {e}")