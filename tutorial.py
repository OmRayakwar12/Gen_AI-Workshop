import streamlit as st
import pandas as pd
import numpy as np
st.title("Hello GPT")

st.write("This is my streamlit app")
st.text("let's get started")
name = st.text_input("Enter your name")
if st.button("Greet"):
    st.success(f"Hello, {name}")

# how to upload any files / csv file
upload_file = st.file_uploader("Upload a csv", type="csv")
if upload_file:
    df = pd.read_csv(upload_file)
    st.dataframe(df)

st.header("This is header")
st.subheader("This is sub header")
st.markdown("[Link](https://www.python.org/downloads/release/python-3147/)")
st.text_area("Write your message")
st.number_input("pick a number",min_value = 0 , max_value = 10)
st.slider("choose a range",0,100)
st.selectbox("select a fruit",["apple","banana","mango"])
st.multiselect("select laungauge ",["Java","Python","C","C++"])
st.radio("Pick one",["Option A","Option B","Option C"])
st.checkbox("I agree terms and conditions")
if st.checkbox("Show details"):
    st.info("Here are more details")


# form tag
with st.form("Login form"):
    username = st.text_input("Enter username")
    password = st.text_input("password", type="password")
    submitted = st.form_submit_button("Login")

    if submitted:
        st.success(f"Welcome, {username}")

df = pd.DataFrame(np.random.randn(20,3),columns=["A","B","C"])
st.line_chart(df)
st.area_chart(df)
st.bar_chart(df)

st.video("https://www.youtube.com/watch?v=47nc0n-e4_w")
st.image("https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcQykzoZeCE0p7LeuyHnLYCdPP2jju9d5PaMeA&s",caption="sample image")