import streamlit as st
import pickle
from PIL import Image
import pandas as pd

def main():

    st.title("Salary Prediction System")

    image = Image.open('salary.png')
    st.image(image, width=600)

    # Inputs
    job_title = st.selectbox('Job Title',['AI Engineer','Data Analyst','Frontend Developer','Business Analyst','Product Manager','Backend Developer','Machine Learning Engineer','DevOps Engineer','Software Engineer','Cybersecurity Analyst','Data Scientist','Cloud Engineer'])
    experience_years = st.number_input("Experience Years",min_value=0.0,step=0.5)
    education_level = st.selectbox("Education Level",["High School", "Diploma", "Bachelor", "Master", "PhD"])
    skills_count = st.number_input("Skills Count",min_value=0)
    company_size = st.selectbox("Company Size",["Startup", "Small", "Medium", "Large", "Enterprise"])
    location = st.selectbox("Location",['India','Australia','Singapore','Canada','Sweden','USA','Netherlands','Remote','Germany','UK'])
    remote_work = st.radio("Remote Work",["Hybrid", "No", "Yes"])
    certifications = st.number_input("Certifications",min_value=0)

    # Load saved objects
    model = pickle.load(open('model.sav', 'rb'))
    scaler = pickle.load(open('scaler.sav', 'rb'))
    ohe = pickle.load(open('onehot_location.sav', 'rb'))
    te = pickle.load(open('target_name.sav', 'rb'))

    if st.button("Predict Salary"):

        # Create input dataframe
        data = pd.DataFrame([{
            'job_title': job_title,
            'experience_years': experience_years,
            'education_level': education_level,
            'skills_count': skills_count,
            'company_size': company_size,
            'remote_work': remote_work,
            'certifications': certifications}])

        data['education_level'] = data['education_level'].replace({'High School': 0,'Diploma': 1,'Bachelor': 2,'Master': 3,'PhD': 4})
        data['company_size'] = data['company_size'].replace({'Startup': 0,'Small': 1,'Medium': 2,'Large': 3,'Enterprise': 4})
        data['remote_work'] = data['remote_work'].replace({'Hybrid': 0,'No': 1,'Yes': 2})

        # One-hot encode location
        location_df = pd.DataFrame({'location': [location]})

        location_encoded = ohe.transform(location_df)
        location_encoded = pd.DataFrame(location_encoded,columns=ohe.get_feature_names_out(['location']))

        # Combine features
        features = pd.concat([data.reset_index(drop=True),location_encoded.reset_index(drop=True)],axis=1)
        # Target encode job_title
        features = te.transform(features)
        # Scale
        features = scaler.transform(features)
        # Predict
        prediction = model.predict(features)

        st.success("Prediction Completed")
        st.metric(label="Predicted Salary",value=f"${prediction[0]:,.2f}")

    st.markdown("---")

    st.markdown("""
    <div style='text-align:center'>
        <p>Salary Prediction System | Developed using Machine Learning & Streamlit</p>
    </div>
    """, unsafe_allow_html=True)
st.markdown("""
<style>
            
.stApp {background: linear-gradient(135deg, #1f2937, #111827);color: white;}

h1 {color: white !important;text-align: center;}
            
[data-testid="stMetric"] {background-color: #374151;padding: 20px;border-radius: 12px;border: 1px solid #4b5563;}div[data-baseweb="select"] > div {background-color: #374151;}

.stNumberInput input {background-color: #374151;}

.stTextInput input {background-color: #374151;}

section[data-testid="stSidebar"]{background-color: #0f172a;}
            
</style>
""", unsafe_allow_html=True)
main()