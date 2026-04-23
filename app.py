import streamlit as st
import pandas as pd
import pickle
import numpy as np
import os

st.set_page_config(page_title="🏠 Real Estate Advisor", layout="wide")

# -------------------------------
# Path Setup
# -------------------------------
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

MODEL_PATH = os.path.join(BASE_DIR, "models")

# -------------------------------
# Load Models
# -------------------------------
@st.cache_resource
def load_models():
    try:
        reg  = pickle.load(open(os.path.join(MODEL_PATH, 'reg_model.pkl'),       'rb'))
        clf  = pickle.load(open(os.path.join(MODEL_PATH, 'clf_model.pkl'),       'rb'))
        le   = pickle.load(open(os.path.join(MODEL_PATH, 'label_encoders.pkl'),  'rb'))
        cols = pickle.load(open(os.path.join(MODEL_PATH, 'feature_columns.pkl'), 'rb'))
        try:
            mlb = pickle.load(open(os.path.join(MODEL_PATH, 'mlb_amenities.pkl'), 'rb'))
        except Exception:
            mlb = None
        return reg, clf, le, cols, mlb
    except Exception as e:
        st.error("❌ Models load nahi hue!")
        st.write(str(e))
        st.stop()

reg_model, clf_model, label_encoders, feature_columns, mlb = load_models()

# -------------------------------
# Page Title
# -------------------------------
st.title("🏠 Real Estate Investment Advisor")
st.markdown("Property details bharo — AI batayega price aur investment decision 💰")

# -------------------------------
# Sidebar Inputs
# -------------------------------
st.sidebar.header("Enter Property Details")

bhk          = st.sidebar.slider("BHK", 1, 10, 2)
area         = st.sidebar.number_input("Size (SqFt)", 500, 10000, 1200)
bathrooms    = st.sidebar.slider("Bathrooms", 1, 5, 2)
floor_no     = st.sidebar.number_input("Floor No", 0, 50, 2)
total_floors = st.sidebar.number_input("Total Floors", 1, 50, 10)
year_built   = st.sidebar.number_input("Year Built", 1970, 2024, 2010)

keys      = list(label_encoders.keys())
state_key  = 'State'               if 'State'               in keys else None
city_key   = 'City'                if 'City'                in keys else keys[0]
ptype_key  = 'Property_Type'       if 'Property_Type'       in keys else keys[1]
furn_key   = 'Furnished_Status'    if 'Furnished_Status'    in keys else None
facing_key = 'Facing'              if 'Facing'              in keys else None
owner_key  = 'Owner_Type'          if 'Owner_Type'          in keys else None
avail_key  = 'Availability_Status' if 'Availability_Status' in keys else None

if state_key:
    state = st.sidebar.selectbox("State", label_encoders[state_key].classes_)
else:
    state = 0

city          = st.sidebar.selectbox("City",          label_encoders[city_key].classes_)
property_type = st.sidebar.selectbox("Property Type", label_encoders[ptype_key].classes_)
furnished     = st.sidebar.selectbox("Furnished Status",    label_encoders[furn_key].classes_)   if furn_key   else "Unfurnished"
facing        = st.sidebar.selectbox("Facing",              label_encoders[facing_key].classes_) if facing_key else "East"
owner_type    = st.sidebar.selectbox("Owner Type",          label_encoders[owner_key].classes_)  if owner_key  else "Owner"
avail         = st.sidebar.selectbox("Availability Status", label_encoders[avail_key].classes_)  if avail_key  else "Ready_to_Move"

nearby_schools   = st.sidebar.slider("Nearby Schools",   0, 10, 3)
nearby_hospitals = st.sidebar.slider("Nearby Hospitals", 0, 10, 2)
transport        = st.sidebar.slider("Public Transport Accessibility (1-10)", 1, 10, 5)
parking          = st.sidebar.selectbox("Parking Space", [0, 1])
security         = st.sidebar.selectbox("Security",      [0, 1])

amenities_input = []
if mlb:
    amenities_input = st.sidebar.multiselect("Amenities", list(mlb.classes_))

# -------------------------------
# Derived Features
# -------------------------------
age_of_property = 2024 - year_built
amenity_count   = len(amenities_input)

if age_of_property <= 5:
    age_bucket = 0
elif age_of_property <= 15:
    age_bucket = 1
else:
    age_bucket = 2

# -------------------------------
# Encode Categorical
# -------------------------------
def safe_encode(le_dict, key, value):
    try:
        return le_dict[key].transform([value])[0]
    except Exception:
        return 0

city_enc   = safe_encode(label_encoders, city_key,   city)
ptype_enc  = safe_encode(label_encoders, ptype_key,  property_type)
state_enc  = safe_encode(label_encoders, state_key,  state)      if state_key  else 0
furn_enc   = safe_encode(label_encoders, furn_key,   furnished)  if furn_key   else 0
facing_enc = safe_encode(label_encoders, facing_key, facing)     if facing_key else 0
owner_enc  = safe_encode(label_encoders, owner_key,  owner_type) if owner_key  else 0
avail_enc  = safe_encode(label_encoders, avail_key,  avail)      if avail_key  else 0

# -------------------------------
# Exclude target columns from features
# -------------------------------
exclude_cols   = ['Price_in_Lakhs', 'Good_Investment', 'Future_Price_5yr']
model_features = [c for c in feature_columns if c not in exclude_cols]

# -------------------------------
# Step 1 — Predict Price First (without Price_per_SqFt)
# -------------------------------
def build_input(price_per_sqft_val):
    d = {
        'State':                          state_enc,
        'City':                           city_enc,
        'Property_Type':                  ptype_enc,
        'BHK':                            bhk,
        'Size_in_SqFt':                   area,
        'Price_per_SqFt':                 price_per_sqft_val,   # ← key field
        'Year_Built':                     year_built,
        'Furnished_Status':               furn_enc,
        'Floor_No':                       floor_no,
        'Total_Floors':                   total_floors,
        'Age_of_Property':                age_of_property,
        'Nearby_Schools':                 nearby_schools,
        'Nearby_Hospitals':               nearby_hospitals,
        'Public_Transport_Accessibility': transport,
        'Parking_Space':                  parking,
        'Security':                       security,
        'Facing':                         facing_enc,
        'Owner_Type':                     owner_enc,
        'Availability_Status':            avail_enc,
        'Amenity_Count':                  amenity_count,
        'Age_Bucket':                     age_bucket,
        'Clubhouse':   1 if 'Clubhouse'   in amenities_input else 0,
        'Garden':      1 if 'Garden'      in amenities_input else 0,
        'Gym':         1 if 'Gym'         in amenities_input else 0,
        'Playground':  1 if 'Playground'  in amenities_input else 0,
        'Pool':        1 if 'Pool'        in amenities_input else 0,
    }
    df_in = pd.DataFrame([d])
    final = pd.DataFrame(columns=model_features)
    final.loc[0] = 0
    for col in df_in.columns:
        if col in model_features:
            final[col] = df_in[col].values
    return final[model_features].astype(float)

# -------------------------------
# Prediction
# -------------------------------
if st.button("Predict 🚀"):
    try:
        # Step 1 — predict price with placeholder Price_per_SqFt
        temp_df        = build_input(price_per_sqft_val=5000)
        price_lakhs    = reg_model.predict(temp_df)[0]
        price_inr      = price_lakhs * 1_00_000

        # Step 2 — calculate real Price_per_SqFt from predicted price
        real_ppsf      = price_inr / area

        # Step 3 — re-run classifier with correct Price_per_SqFt
        final_df       = build_input(price_per_sqft_val=real_ppsf)
        invest         = clf_model.predict(final_df)[0]

        # Step 4 — also re-predict price with real ppsf for accuracy
        price_lakhs    = reg_model.predict(final_df)[0]
        price_inr      = price_lakhs * 1_00_000
        future_5yr     = price_lakhs * 1.30

        # -------------------------------
        # Display Results
        # -------------------------------
        st.markdown("### 🎯 Prediction Results")

        col1, col2 = st.columns(2)
        with col1:
            st.success(f"💰 Estimated Price: ₹ {price_lakhs:.2f} Lakhs\n\n(₹ {int(price_inr):,})")
        with col2:
            if invest:
                st.success(f"📈 Good Investment: Yes ✅")
            else:
                st.warning(f"📉 Good Investment: No ❌")

        st.markdown("---")
        col3, col4, col5 = st.columns(3)
        with col3:
            st.metric("Price (Lakhs)",  f"₹ {price_lakhs:.2f}L")
        with col4:
            st.metric("Price per SqFt", f"₹ {int(real_ppsf):,}")
        with col5:
            st.metric("Est. 5yr Value", f"₹ {future_5yr:.2f}L")

    except Exception as e:
        st.error("❌ Prediction failed")
        st.write(str(e))

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.caption("Built with ❤️ using Streamlit")