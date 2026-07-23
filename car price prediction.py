import streamlit as st
import pandas as pd
import datetime
import xgboost as xgb

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="wide"
)

# ------------------ LOAD MODEL ------------------
model = xgb.XGBRegressor()
model.load_model("xgb_model.json")

# ------------------ CUSTOM CSS ------------------
st.markdown("""
<style>

.stApp{
background: linear-gradient(135deg,#0f2027,#203a43,#2c5364);
color:white;
}

.main-title{
text-align:center;
font-size:45px;
font-weight:bold;
color:white;
}

.sub-title{
text-align:center;
font-size:18px;
color:#dddddd;
margin-bottom:30px;
}

.card{
background:rgba(255,255,255,0.08);
padding:20px;
border-radius:20px;
box-shadow:0px 8px 20px rgba(0,0,0,0.3);
backdrop-filter:blur(10px);
}

.stButton>button{
width:100%;
background:linear-gradient(to right,#00c6ff,#0072ff);
color:white;
font-size:22px;
font-weight:bold;
border-radius:15px;
height:60px;
border:none;
}

.stButton>button:hover{
background:linear-gradient(to right,#36d1dc,#5b86e5);
transform:scale(1.03);
}

div[data-testid="metric-container"]{
background:white;
padding:20px;
border-radius:15px;
box-shadow:0 5px 15px rgba(0,0,0,.2);
}

</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ------------------

st.markdown("<h1 class='main-title'>🚗 AI Car Price Predictor</h1>",
            unsafe_allow_html=True)

st.markdown("<p class='sub-title'>Predict the resale value of your car instantly using Machine Learning</p>",
            unsafe_allow_html=True)

progress = st.progress(0)

# ---------------- INPUTS ------------------

left, right = st.columns(2)

with left:

    st.markdown("### 🚘 Car Details")

    present_price = st.number_input(
        "Ex-showroom Price (Lakhs)",
        2.5,
        25.0,
        step=0.5
    )

    kms = st.number_input(
        "Kilometers Driven",
        100,
        500000,
        step=500
    )

    fuel = st.selectbox(
        "Fuel Type",
        ["Petrol","Diesel","CNG"]
    )

    seller = st.selectbox(
        "Seller Type",
        ["Dealer","Individual"]
    )

with right:

    st.markdown("### ⚙ Additional Details")

    transmission = st.selectbox(
        "Transmission",
        ["Manual","Automatic"]
    )

    owner = st.slider(
        "Previous Owners",
        0,
        3,
        0
    )

    current_year = datetime.datetime.now().year

    purchase_year = st.slider(
        "Purchase Year",
        1995,
        current_year,
        2018
    )

age = current_year - purchase_year

progress.progress(100)

# ---------------- ENCODING ------------------

fuel_map = {
    "Petrol":0,
    "Diesel":1,
    "CNG":2
}

seller_map = {
    "Dealer":0,
    "Individual":1
}

transmission_map = {
    "Manual":0,
    "Automatic":1
}

data = pd.DataFrame({
    "Present_Price":[present_price],
    "Kms_Driven":[kms],
    "Fuel_Type":[fuel_map[fuel]],
    "Seller_Type":[seller_map[seller]],
    "Transmission":[transmission_map[transmission]],
    "Owner":[owner],
    "Age":[age]
})

st.divider()

# ---------------- PREDICT ------------------

if st.button("🚀 Predict Car Price"):

    prediction = model.predict(data)[0]

    st.balloons()

    st.success("Prediction Completed Successfully!")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "💰 Predicted Price",
        f"₹ {prediction:.2f} Lakh"
    )

    c2.metric(
        "🚗 Car Age",
        f"{age} Years"
    )

    c3.metric(
        "🛣 Distance",
        f"{kms:,} km"
    )

    st.markdown("## 📊 Price Comparison")

    chart = pd.DataFrame({
        "Price":[present_price,prediction]
    },index=["Original","Predicted"])

    st.bar_chart(chart)

    if prediction > present_price*0.8:
        st.info("🌟 Excellent resale value! Your car retains its value well.")
    elif prediction > present_price*0.5:
        st.warning("🙂 Good resale value. The car has moderate depreciation.")
    else:
        st.error("⚠ Low resale value due to age, mileage, or ownership history.")

# ---------------- SIDEBAR ------------------

st.sidebar.image("https://img.icons8.com/color/480/car.png", width=150)

st.sidebar.title("🚗 Car Price Predictor")

st.sidebar.write("""
### Features

✅ XGBoost Model

✅ Instant Prediction

✅ Interactive Dashboard

✅ Beautiful UI

✅ Machine Learning Powered
""")

st.sidebar.info("Built with ❤️ using Streamlit")
