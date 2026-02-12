import streamlit as st
import pandas as pd
import numpy as np
import joblib 

st.title('Algerian Forest Fires')

RH = st.number_input('Enter RH')
WS = st.number_input(' Enter WS')
Rain = st.number_input('Enter Rain')
FFMC = st.number_input('Enter FFMC')
DMC = st.number_input('Enter DMC')
DC = st.number_input('Enter DC')
ISI = st.number_input('Enter ISI')
BUI = st.number_input('Enter BUI')
FWI = st.number_input('Enter FWI')
region = st.number_input('Enter Region')
clas = st.number_input('Enter clas')

inputs = np.array([RH,WS,Rain,FFMC,DMC,DC,ISI,BUI,FWI,region,clas]).reshape(1,-1)

model = joblib.load('rand_model.pkl')

if st.button('Predict'):
    result = model.predict(inputs)
    st.write(result)
    


