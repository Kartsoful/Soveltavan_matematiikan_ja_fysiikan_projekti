import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt


def add_distance_velocity(df, lat_col='Latitude', lon_col='Longitude', time_col='Time (s)'):

    """
    Adds distance (meters) and velocity (m/s) columns to a DataFrame
    using the Haversine formula.
    """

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

    """
    Calculate steps by counting zero crossings in acceleration data
    """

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

def step_count_by_fourier(df, acc_col= 'acc', time_col = 'Time'):

    """
    Calculate the number of steps from acceleration data
    """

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

acc_path = "./LinearAcceleration.csv"
location_path = "./Location.csv"
# Leikataan alusta sekä lopusta turha data
start_time = 40
end_time = 685

# Luetaan alkuperäinen data
acc_raw = pd.read_csv(acc_path, sep=",")
location_raw = pd.read_csv(
    location_path,
    sep=",",
    header=None,
    skiprows=1,
    names=[
        "Time (s)",
        "Latitude",
        "Longitude",
        "Height (m)",
        "Velocity (m/s)",
        "Direction (°)",
        "Horizontal Accuracy (m)",
        "Vertical Accuracy (m)"
    ]
)

# Rajataan data aikavälille 40–685 s
acc_df = acc_raw[
    (acc_raw["Time (s)"] >= start_time) &
    (acc_raw["Time (s)"] <= end_time)
].copy()

# Lasketaan askeleet nollan ylitysten perusteella
steps_crossing_zero = step_count_by_zero_crossing(acc_df,acc_col='Linear Acceleration y (m/s^2)',time_col='Time (s)')
# Lasketaan askeleet Fourier-analyysin perusteella
steps_by_fourier = step_count_by_fourier(acc_df,acc_col='Linear Acceleration y (m/s^2)',time_col='Time (s)')

# Rajataan data aikavälille 40–685 s
location_df = location_raw[
    (location_raw["Time (s)"] >= start_time) &
    (location_raw["Time (s)"] <= end_time)
].copy()

# Lasketaan kuljettu matka ja keskinopeus
distance, avg_velocity = add_distance_velocity(location_df, lat_col='Latitude', lon_col='Longitude', time_col='Time (s)')

avg_step_length = distance / steps_crossing_zero

print("Askelmäärä suodattamalla on:", round(steps_crossing_zero))
print("Askelmäärä fourier menetelmällä on:", round(steps_by_fourier))
print("Mittaamalla kuljettu matka on:", round(distance/1000, 2), "km")
print("Keskinopeus on:", round(avg_velocity, 2), "m/s")
print("Keskiaskeleen pituus on:", round(avg_step_length * 100), "cm")


# steps = step_count(acc_df, acc_col='Linear Acceleration y (m/s^2)', time_col='Time (s)')
# print("Askelmäärä on: ", steps)

