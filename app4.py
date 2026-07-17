import pickle
import streamlit as st

classifier=pickle.load(open("svm_heart.pkl","rb"))

sc=pickle.load(open("scaler.pkl","rb"))

st.title("💓 Heart Disease Prediction App")

st.write("Enter the patient Details to predict the Presence or Absense of the Heart Disease")

age=st.number_input("Age",min_value=10,max_value=120,value=60)
sex=st.selectbox("Sex",[0,1])
cp=st.selectbox("Chest Pain Type",[1,2,3,4])
bp=st.number_input("Blood Pressure",min_value=80,max_value=220,value=120)
chol=st.number_input("Cholestrol",min_value=100,max_value=600,value=200)
fbs = st.selectbox("FBS over 120", [0, 1])
ekg = st.selectbox("EKG results", [0, 1, 2])
max_hr = st.number_input("Max HR", min_value=60, max_value=220, value=150)
ex_angina = st.selectbox("Exercise Angina", [0, 1])
st_depression = st.number_input("ST Depression", min_value=0.0, max_value=10.0, value=1.0)
slope = st.selectbox("Slope of ST", [1, 2, 3])
vessels = st.selectbox("Number of vessels fluro", [0, 1, 2, 3])
thallium = st.selectbox("Thallium", [3, 6, 7])


if st.button('predict'):
  sample=[[age,sex,cp,bp,chol,fbs,ekg,max_hr,ex_angina,st_depression,slope,vessels,thallium]]

  sample_scaled=sc.transform(sample)

  prediction=classifier.predict(sample_scaled)

  result="Presence" if prediction[0]==1 else "Absense"

  st.success(f"predicition:{result}")