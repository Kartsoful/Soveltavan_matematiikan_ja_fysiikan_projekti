import streamlit as st
import pandas as pd
import folium
from streamlit_folium import st_folium

path = "Location.csv"
df = pd.read_csv(path)



st.title("Projekti")

st.write("Keskinopeus on :", df['Speed (m/s)'].mean(), "m/s")
st.write("Kokonaismatka on :", df['Distance (km)'].max(), "km")

