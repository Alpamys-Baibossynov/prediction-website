import joblib
import numpy as np
import pandas as pd
import streamlit as st

#metadata and layout
st.set_page_config(page_title='Term Deposit Predictor', layout='centered')

model = joblib.load('model.joblib') #load the pipeline

#header and intro
st.title('Bank Term Deposit Subscription Predictor')
st.write(
    'This web application predicts whether a client will subscribe to a term deposit'
    'using the model trained on the dataset of previous campaigns.'
    'Output is either "yes", or "no".'
)

#helper function
def label(pdays:int) -> str:
    if pdays == -1:
        return 'Not contacted'
    if pdays <= 90:
        return '0-90'
    if pdays <= 180:
        return '91-180'
    return '180+'


col1, col2 = st.columns(2) #splitting the input form

# LEFT COLUMN
with col1:
    age = st.number_input(
        'Age', min_value=18, max_value=100, value=40)
    job = st.selectbox(
        'Job', ['admin.', 'blue-collar', 'entrepreneur', 'housemaid', 
                'management', 'retired', 'self-employed', 'services',
                'student', 'technician', 'unemployed', 'unknown'])
    marital = st.selectbox(
        'Marital status', ['married', 'single', 'divorced'])
    education = st.selectbox(
        'Education', ['primary', 'secondary', 'tertiary', 'unknown'])
    default = st.selectbox('Credit in default?', ['no', 'yes'])
    balance = st.number_input('Account balance (EUR)', value=1000)
    housing = st.selectbox('Housing loan?', ['yes', 'no'])
    loan = st.selectbox('Personal loan?', ['no', 'yes'])
    
# RIGHT COLUMMN
with col2:
    contact = st.selectbox(
        'Contact communication type', ['cellular', 'telephone', 'unknown'])
    day = st.slider(
        'Last contact of month',
        min_value=1, max_value=31, value=15)
    month = st.selectbox(
        'Last contact month',
        ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 
         'jul', 'aug', 'sep', 'oct', 'nov', 'dec'])
    campaign = st.number_input(
        'Contacts during this campaign', 
        min_value=1, max_value=60, value=2)
    pdays = st.number_input(
        'Days since last contact (-1 = not contacted before)',
        min_value=-1, max_value=999, value=-1)
    previous = st.number_input(
        'Contacts before this campaign',
        min_value=0, max_value=300, value=0)
    poutcome = st.selectbox(
        'Outcome of previous campaign',
        ['unknown', 'other', 'failure', 'success'])


#inference (classification prediction)
if st.button('Predict'):
    balance_signed_log = float(np.sign(balance) * np.log1p(abs(balance))) #signed log transformation
    pdays_group = label(int(pdays)) #categorizing
    
    input_df = pd.DataFrame(
        [
            {
                'age': int(age),
                'job': job,
                'marital': marital,
                'education': education,
                'default': default,
                'housing': housing,
                'loan': loan,
                'contact': contact,
                'day': int(day),
                'month': month,
                'campaign': int(campaign),
                'previous': int(previous),
                'poutcome': poutcome,
                'balance_signed_log': balance_signed_log,
                'pdays_group': pdays_group
            }
        ]
    )
    
    #prediction
    pred = int(model.predict(input_df)[0])
    
    if pred == 1:
        label_text = 'yes (Likely to subscribe)'
    else:
        label_text = 'no (Unlikely to subscribe)'
        
    st.success(f'Prediction: {label_text}')