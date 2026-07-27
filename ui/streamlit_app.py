import streamlit as st, requests
st.title("🛒 Review Radar")
review = st.text_area("Customer review")
if st.button("Handle"):
    r = requests.post("http://localhost:8056/handle", json={"text": review})
    st.write(r.json()["reply"])