"""
Pollution Hotspot Detection – Complete Project
Author: Your Name
----------------------------------------------
Features:
1. Load or create a pollution dataset
2. Pre-process & label hotspots (AQI > 150)
3. Train a Random Forest classifier
4. Cluster locations using K-Means
5. Visualize results with Matplotlib & Folium
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.cluster import KMeans
import folium

# ------------------------------------------------------------------
# 1. Load or Create Dataset
# ------------------------------------------------------------------
# If you have real data, replace this block with:
# df = pd.read_csv("your_air_quality_data.csv")

data = {
    'city': ['Delhi','Mumbai','Chennai','Kolkata','Bengaluru',
             'Lucknow','Patna','Kanpur','Jaipur','Ahmedabad'],
    'lat': [28.6,19.0,13.0,22.5,12.9,26.8,25.6,26.5,26.9,23.0],
    'lon': [77.2,72.8,80.2,88.3,77.6,80.9,85.1,80.3,75.8,72.6],
    'PM2.5': [180,95,60,130,85,200,250,170,150,100],
    'PM10':  [250,150,110,180,140,280,300,200,190,130],
    'NO2':   [45,30,20,40,22,55,60,48,50,35],
    'SO2':   [18,12,10,15,9,22,25,20,19,11],
    'CO':    [1.2,0.8,0.5,1.0,0.7,1.4,1.8,1.1,1.0,0.9],
    'O3':    [30,25,20,28,22,35,40,32,34,26],
}
df = pd.DataFrame(data)

# Label as hotspot if AQI > 150
df['AQI'] = (0.5*df['PM2.5'] + 0.5*df['PM10'])/2  # simple AQI proxy
df['hotspot'] = (df['AQI'] > 150).astype(int)

print("Initial Dataset:\n", df.head())

# ------------------------------------------------------------------
# 2. Train/Test Split & Random Forest Model
# ------------------------------------------------------------------
X = df[['PM2.5','PM10','NO2','SO2','CO','O3']]
y = df['hotspot']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred))

# ------------------------------------------------------------------
# 3. Clustering for Hotspot Detection
# ------------------------------------------------------------------
coords = df[['lat','lon']]
kmeans = KMeans(n_clusters=3, random_state=42).fit(coords)
df['cluster'] = kmeans.labels_

# ------------------------------------------------------------------
# 4. Visualizations
# ------------------------------------------------------------------

# (a) Scatter Map with Hotspots
plt.figure(figsize=(8,6))
colors = df['hotspot'].map({1:'red', 0:'green'})
plt.scatter(df['lon'], df['lat'], c=colors, s=200, alpha=0.7, edgecolors="black")
for _, row in df.iterrows():
    plt.text(row['lon']+0.1, row['lat']+0.1, row['city'], fontsize=8)
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Pollution Hotspot Detection – Scatter Plot")
plt.show()

# (b) AQI Bar Plot
plt.figure(figsize=(9,5))
plt.bar(df['city'], df['AQI'], color=colors)
plt.axhline(150, color='blue', linestyle='--', label="AQI Safe Limit (150)")
plt.title("AQI Levels by City")
plt.xlabel("City")
plt.ylabel("AQI")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()

# ------------------------------------------------------------------
# 5. Interactive Folium Map
# ------------------------------------------------------------------
m = folium.Map(location=[df['lat'].mean(), df['lon'].mean()], zoom_start=5)

for _, row in df.iterrows():
    folium.CircleMarker(
        location=[row['lat'], row['lon']],
        radius=max(4, row['PM2.5']/25),
        color='red' if row['hotspot']==1 else 'green',
        fill=True,
        fill_opacity=0.6,
        popup=(f"{row['city']}<br>"
               f"AQI: {row['AQI']:.1f}<br>"
               f"Cluster: {row['cluster']}")
    ).add_to(m)

m.save("pollution_hotspots_map.html")
print("\n✅ Interactive map saved as 'pollution_hotspots_map.html' (open in a browser).")
