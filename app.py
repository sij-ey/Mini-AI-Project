import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. Page Configuration
st.set_page_config(page_title="Nairobi Property Valuer", page_icon="🏠", layout="wide")

# 2. Custom CSS for Styling
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #007BFF;
        color: white;
    }
    .prediction-card {
        padding: 20px;
        background-color: white;
        border-radius: 10px;
        border-left: 5px solid #007BFF;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.1);
    }
    </style>
    """, unsafe_allow_html=True)

# 3. Header Section
st.title("🏠 Nairobi House Price Prediction Tool")
st.markdown("---")

# 4. Layout: Two Columns
col1, col2 = st.columns([1, 2], gap="large")

with col1:
    st.header("📍 Property Details")
    location = st.selectbox("Select Neighborhood", ("Karen", "Kilimani", "Westlands", "Ruaka", "Syokimau", "Langata", "Runda"))
    size = st.number_input("Floor Area (sqm)", min_value=30, value=120)
    
    # Use columns for smaller inputs
    sub_col1, sub_col2 = st.columns(2)
    bedrooms = sub_col1.number_input("Bedrooms", 1, 10, 3)
    bathrooms = sub_col2.number_input("Bathrooms", 1, 10, 2)
    
    is_gated = st.checkbox("Gated Community")
    predict_btn = st.button("Calculate Market Value")

with col2:
    st.header("📊 Valuation Result")
    if predict_btn:
        try:
            model = joblib.load('house_model.pkl')
            input_data = pd.DataFrame([[size, bedrooms, bathrooms, int(is_gated)]], 
                                     columns=['Size_sqm', 'Bedrooms', 'Bathrooms', 'Gated_Community'])
            
            # Make Prediction
            pred_log = model.predict(input_data)
            pred_ksh = np.expm1(pred_log)[0]
            
            # Display result in a nice Card
            st.markdown(f"""
                <div class="prediction-card">
                    <h3 style='margin-top:0;'>Estimated Market Value</h3>
                    <h1 style='color: #007BFF;'>KSh {pred_ksh:,.0f}</h1>
                    <p style='color: gray;'>Based on current market trends in {location}.</p>
                </div>
            """, unsafe_allow_html=True)
            
            # Add a Metric for comparison
            st.metric(label="Price per Sqm", value=f"KSh {pred_ksh/size:,.0f}")
            
        except Exception as e:
            st.error("Please run the training script (train.py) first to generate the model!")
    else:
        st.info("Fill in the details on the left and click 'Calculate' to see the estimate.")