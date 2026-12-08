import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
from scipy.signal import butter, filtfilt

def read_data(acc_path, location_path):
    acc_raw = pd.read_csv(acc_path)
    location_raw = pd.read_csv(location_path, header=None, skiprows=1, names=[
        "Time (s)",
        "Latitude",
        "Longitude",
        "Height (m)",
        "Velocity (m/s)",
        "Direction (°)",
        "Horizontal Accuracy (m)",
        "Vertical Accuracy (m)"
    ])
    return acc_raw, location_raw

def add_distance_velocity(df, lat_col='Latitude', lon_col='Longitude', time_col='Time (s)'):

    df = df.copy()
    df = df.sort_values(time_col)
    # Earth radius in meters
    R = 6371000  
    # Convert degrees to radians
    lat = np.radians(df[lat_col])
    lon = np.radians(df[lon_col])
    # Shift coordinates
    lat_prev = lat.shift(1)
    lon_prev = lon.shift(1)
    # Haversine formula
    dlat = lat - lat_prev
    dlon = lon - lon_prev
    a = np.sin(dlat / 2)**2 + np.cos(lat_prev) * np.cos(lat) * np.sin(dlon / 2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    distance = R * c  # meters
    df['distance_m'] = distance
    df['total_distance'] = np.cumsum(distance)
    # Time difference in seconds
    time_diff = df[time_col].diff()#.dt.total_seconds()
    # Velocity in m/s
    df['velocity_mps'] = df['distance_m'] / time_diff
    #Ignore outliers
    threshold = 5 * df['velocity_mps'].std()
    df.loc[df['velocity_mps'] > threshold,'velocity_mps'] = np.nan

    df.head()
    avg_velocity = df['velocity_mps'].mean()
    distance = df['total_distance'].iloc[-1]
    return distance, avg_velocity

def butter_lowpass_filter(data, cutoff, fs, nyq, order):
    normal_cutoff = cutoff / nyq
    # Get the filter coefficients
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = filtfilt(b, a, data)
    return y

def step_count_by_zero_crossing(df, acc_col='acc', time_col='Time'):

    # Calculate steps by counting zero crossings in acceleration data

    T = np.max(df[time_col]) - np.min(df[time_col])
    n = len(df[time_col])
    f_s = n / T
    nyq = f_s / 2
    order = 3
    cutoff = 1 / 0.35 # Tämä arvo testattu sopivaksi "Testailua.ipynb" notebookissa

    df['acc_filt'] = butter_lowpass_filter(df[acc_col], cutoff, f_s, nyq, order)

    # Etsitään nollan ylitykset
    zero_crossings = np.where(np.diff(np.sign(df['acc_filt'])))[0]

    # Askelmäärä
    steps = len(zero_crossings) / 2

    return steps

def filtered_signal(df, acc_col='acc', time_col='Time'):
    T = np.max(df[time_col] - np.min(df[time_col]))
    n = len(df[time_col])
    fs = n / T
    nyq = fs / 2
    order = 3
    cutoff = 1 / 0.35 # Tämä arvo testattu sopivaksi "Testailua.ipynb" notebookissa

    df['acc_filt'] = butter_lowpass_filter(df[acc_col],cutoff,fs,nyq,order,)
    return df

def step_count_by_fourier(df, acc_col= 'acc', time_col = 'Time'):

    # Calculate the number of steps from acceleration data

    signal = df[acc_col]
    t = df[time_col] #Time in seconds
    N = len(signal) #Number of samples
    dt = np.max(t)/N #Sampling interval

    #Fourier-analysis
    fourier = np.fft.fft(signal,N) #Fourier
    psd = fourier*np.conj(fourier)/N #PSD
    freq = np.fft.fftfreq(N,dt) #Freq
    L = np.arange(1,int(N/2)) #Remove negative 
    f_max = freq[L][psd[L] == np.max(psd[L])][0] 
    #T = 1/f_max #Askeleeseen kuluva aika, eli jaksonaika (oletettaen, että dominoiva taajuus on askeltaajuus)
    steps =  f_max*np.max(t) #Askelmäärä. Voi laskema myös np.max(t)/T
    return steps

def teho_pektri(dt, f, N, x_min, x_max):
    fourier = np.fft.fft(f, N)
    psd = fourier * np.conj(fourier) / N
    frequencies = np.fft.fftfreq(N, dt)
    positive_frequencies = np.arange(1, np.floor(N / 2), dtype='int')

    psd_data = pd.DataFrame({
        "Frequency (Hz)": frequencies[positive_frequencies],
        "PSD": psd[positive_frequencies].real,
    })

    visible_psd = psd_data[
        (psd_data["Frequency (Hz)"] >= x_min)
        & (psd_data["Frequency (Hz)"] <= x_max)
    ]

    st.line_chart(
        visible_psd,
        x="Frequency (Hz)",
        y="PSD",
        x_label="Taajuus (Hz)",
        y_label="Tehospektri"
    )

def plot_filtered_signal(df):

    intervals = [
        ("Slow walk", 100, 120),
        ("Fast walk", 300, 320),
        ("Run", 500, 520)
    ]

    for type, start, end in intervals:
        subset = df[(df["Time (s)"] >= start) & (df["Time (s)"] <= end)]
        st.subheader(f"Filtered signal - {type}")
        st.line_chart(
            subset,
            x="Time (s)",
            y="acc_filt",
            y_label="Acceleration y [m/s^2]",
            x_label="Time (s)",
        )

def map_view(df, lat_col='Latitude', lon_col='Longitude'):
    #Create a map where the center is at start_lat start_long and zoom level is defined
    start_lat = df['Latitude'].mean()
    start_long = df['Longitude'].mean()
    map = folium.Map(location = [start_lat,start_long], zoom_start = 16)
    #Draw the map
    folium.PolyLine(df[['Latitude','Longitude']], color = 'blue', weight = 3.5, opacity = 1).add_to(map)

    #Define map dimensions and show the map
    st_map = st_folium(map, width=900, height=650)

# Datan URLit
acc_url = "https://raw.githubusercontent.com/Kartsoful/Soveltavan_matematiikan_ja_fysiikan_projekti/refs/heads/main/LinearAcceleration.csv"
location_url = "https://raw.githubusercontent.com/Kartsoful/Soveltavan_matematiikan_ja_fysiikan_projekti/refs/heads/main/Location.csv"

# Ladataan data
acc_raw, location_raw = read_data(acc_url, location_url)

# Rajataan data aikavälille 40–685 s
start_time = 40
end_time = 685

acc_df = acc_raw[
    (acc_raw["Time (s)"] >= start_time) &
    (acc_raw["Time (s)"] <= end_time)
].copy()

location_df = location_raw[
    (location_raw["Time (s)"] >= start_time) &
    (location_raw["Time (s)"] <= end_time)
].copy()

# Lasketaan askeleet nollan ylitysten perusteella
steps_crossing_zero = step_count_by_zero_crossing(acc_df,acc_col='Linear Acceleration y (m/s^2)',time_col='Time (s)')

# Lasketaan askeleet Fourier-analyysin perusteella
steps_by_fourier = step_count_by_fourier(acc_df,acc_col='Linear Acceleration y (m/s^2)',time_col='Time (s)')

# Lasketaan kuljettu matka ja keskinopeus
distance, avg_velocity = add_distance_velocity(location_df, lat_col='Latitude', lon_col='Longitude', time_col='Time (s)')

# Lasketaan keskimääräinen askelpituus
avg_step_length = distance / steps_crossing_zero

# Suodatettu signaali
signal_filtered = filtered_signal(acc_df, acc_col='Linear Acceleration y (m/s^2)', time_col='Time (s)')

# Tulostetaan streamlit-näkymä


st.title("Projekti")

st.write("Tässä projektissa analysoidaan kävely- ja juoksudataa, joka on kerätty älypuhelimen kiihtyvyysanturilla ja GPS:llä. \
         Itse juoksulenkki kesti yhteensä noin 13 minuuttia, mutta odotin alussa 40 sekuntia ennen kuin aloitin juoksun. \
         Vastaavasti lopusta on leikattu kaikki turha pois. \
         Näin ollen analysoitava aikaväli on 40–685 s") 

st.write("Askelmäärä suodattamalla on:", round(steps_crossing_zero))
st.write("Askelmäärä fourier menetelmällä on:", round(steps_by_fourier))
st.write("Mittaamalla kuljettu matka on:", round(distance/1000, 2), "km")
st.write("Keskinopeus on:", round(avg_velocity, 2), "m/s")
st.write("Keskiaskeleen pituus on:", round(avg_step_length * 100), "cm")

st.write("Alla kolme kuvaajaa, jotka esittävät suodatettua signaalia eri kävely- ja juoksuvaiheissa." \
" Otannat on tehty aikaväleillä 100–105 s, 300–305 s ja 500–505 s. ")
plot_filtered_signal(signal_filtered)

st.subheader("Tehospektri")
teho_pektri(
    acc_df["Time (s)"].diff().median(),
    acc_df["Linear Acceleration y (m/s^2)"],
    len(acc_df),
    x_min=0,
    x_max=5
)

st.subheader("Karttanäkymä")
map_view(location_df, lat_col='Latitude', lon_col='Longitude')