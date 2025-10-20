import streamlit as st
import pandas as pd
from snowflake.snowpark.context import get_active_session
import plotly.express as px
from prophet import Prophet 
from sklearn.ensemble import IsolationForest

import numpy as np
import plotly.express as px
from sklearn.cluster import MiniBatchKMeans
import numpy as np
# Get Snowflake session
session = get_active_session()

st.set_page_config(page_title="Flight Radar Professional Dashboard", layout="wide")
st.title("✈️Flight Radar — Live Professional Dashboard")

# -----------------
# Refresh controls
# -----------------
refresh_interval = st.sidebar.slider("Refresh interval (seconds)", 5, 60, 10)
refresh_button = st.sidebar.button("Refresh Now")

# Helper function to lowercase columns
def lowercase_df(df):
    df.columns = [c.lower() for c in df.columns]
    return df

if refresh_button:


    agg_query = """
        SELECT
            COUNT(*) AS TOTAL_FLIGHTS,
            SUM(CASE WHEN ON_GROUND = TRUE THEN 1 ELSE 0 END) AS ON_GROUND,
            SUM(CASE WHEN ON_GROUND = FALSE THEN 1 ELSE 0 END) AS IN_AIR,
            AVG(VELOCITY) AS AVG_VELOCITY,
            AVG(BARO_ALTITUDE) AS AVG_BARO_ALTITUDE,
            AVG(GEO_ALTITUDE) AS AVG_GEO_ALTITUDE
        FROM FLIGHT_DB.RADAR.FLIGHT_RADAR
    """
    agg_df = lowercase_df(session.sql(agg_query).to_pandas())
    total_flights = int(agg_df["total_flights"].iloc[0])
    on_ground = int(agg_df["on_ground"].iloc[0])
    in_air = int(agg_df["in_air"].iloc[0])
    avg_velocity = round(agg_df["avg_velocity"].iloc[0], 1) if pd.notna(agg_df["avg_velocity"].iloc[0]) else 0
    avg_baro = round(agg_df["avg_baro_altitude"].iloc[0], 1) if pd.notna(agg_df["avg_baro_altitude"].iloc[0]) else 0
    avg_geo = round(agg_df["avg_geo_altitude"].iloc[0], 1) if pd.notna(agg_df["avg_geo_altitude"].iloc[0]) else 0

    # Extra insights
    extra_query = """
        SELECT
            MAX(VELOCITY) AS MAX_VELOCITY,
            MAX(BARO_ALTITUDE) AS MAX_BARO_ALTITUDE,
            MIN(BARO_ALTITUDE) AS MIN_BARO_ALTITUDE,
            MAX(GEO_ALTITUDE) AS MAX_GEO_ALTITUDE,
            MIN(GEO_ALTITUDE) AS MIN_GEO_ALTITUDE
        FROM FLIGHT_DB.RADAR.FLIGHT_RADAR
    """
    extra_df = lowercase_df(session.sql(extra_query).to_pandas())
    max_velocity = pd.to_numeric(extra_df["max_velocity"], errors="coerce").iloc[0]
    max_baro = pd.to_numeric(extra_df["max_baro_altitude"], errors="coerce").iloc[0]
    min_baro = pd.to_numeric(extra_df["min_baro_altitude"], errors="coerce").iloc[0]


   
    st.subheader("🌐 Flight Overview")
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Total Flights", f"{total_flights:,}")
    k2.metric("In Air", f"{in_air:,}")
    k3.metric("On Ground", f"{on_ground:,}")
    k4.metric("Avg Velocity (m/s)", f"{avg_velocity}")
    k5.metric("Avg Baro Altitude (m)", f"{avg_baro}")


    st.subheader("📊 Insights")
    e1, e2, e3, e4, e5 = st.columns(5)
    e1.metric("Max Velocity (m/s)", f"{max_velocity:.1f}" if pd.notna(max_velocity) else "N/A")
    e2.metric("Max Baro Altitude (m)", f"{max_baro:.1f}" if pd.notna(max_baro) else "N/A")
    e3.metric("Min Baro Altitude (m)", f"{min_baro:.1f}" if pd.notna(min_baro) else "N/A")



    country_query = """
        SELECT ORIGIN_COUNTRY, COUNT(*) AS FLIGHT_COUNT
        FROM FLIGHT_DB.RADAR.FLIGHT_RADAR
        GROUP BY ORIGIN_COUNTRY
        ORDER BY FLIGHT_COUNT DESC
        LIMIT 12
    """
    country_df = lowercase_df(session.sql(country_query).to_pandas())
    st.subheader("🌎 Flights by Country")
    if not country_df.empty:
        fig_country = px.bar(country_df, x="origin_country", y="flight_count",
                             text="flight_count", color="flight_count",
                             labels={"origin_country":"Country","flight_count":"Flights"})
        st.plotly_chart(fig_country, use_container_width=True)

    # -----------------
    # Flights In-Air vs On-Ground
    # -----------------
    st.subheader("🛬 Flight Status Distribution")
    status_df = pd.DataFrame({
        "status": ["In Air", "On Ground"],
        "count": [in_air, on_ground]
    })
    fig_status = px.pie(status_df, names="status", values="count", hole=0.4,
                        color_discrete_sequence=px.colors.qualitative.Set2)
    st.plotly_chart(fig_status, use_container_width=True)


    velocity_query = """
        SELECT VELOCITY
        FROM FLIGHT_DB.RADAR.FLIGHT_RADAR
        WHERE VELOCITY IS NOT NULL
        LIMIT 5000
    """
    velocity_df = lowercase_df(session.sql(velocity_query).to_pandas())
    st.subheader("🚀 Velocity Distribution")
    fig_vel = px.histogram(velocity_df, x="velocity", nbins=30,
                           labels={"velocity":"Velocity (m/s)"},
                           color_discrete_sequence=["#636EFA"])
    st.plotly_chart(fig_vel, use_container_width=True)


    baro_query = """
        SELECT BARO_ALTITUDE
        FROM FLIGHT_DB.RADAR.FLIGHT_RADAR
        WHERE BARO_ALTITUDE IS NOT NULL
        LIMIT 5000
    """
    baro_df = lowercase_df(session.sql(baro_query).to_pandas())
    st.subheader("🛰️ Baro Altitude Distribution")
    fig_baro = px.histogram(baro_df, x="baro_altitude", nbins=30,
                            labels={"baro_altitude":"Baro Altitude (m)"},
                            color_discrete_sequence=["#EF553B"])
    st.plotly_chart(fig_baro, use_container_width=True)




  
    callsign_query = """
        SELECT CALLSIGN, COUNT(*) AS FLIGHT_COUNT
        FROM FLIGHT_DB.RADAR.FLIGHT_RADAR
        WHERE CALLSIGN IS NOT NULL
        GROUP BY CALLSIGN
        ORDER BY FLIGHT_COUNT DESC
        LIMIT 12
    """
    callsign_df = lowercase_df(session.sql(callsign_query).to_pandas())
    st.subheader("🛫 Top Callsigns")
    if not callsign_df.empty:
        fig_callsign = px.bar(callsign_df, x="callsign", y="flight_count",
                              text="flight_count", color="flight_count",
                              labels={"callsign":"Callsign","flight_count":"Flights"})
        st.plotly_chart(fig_callsign, use_container_width=True)


    loc_query = """
        SELECT LATITUDE, LONGITUDE, ORIGIN_COUNTRY
        FROM FLIGHT_DB.RADAR.FLIGHT_RADAR
        WHERE LATITUDE IS NOT NULL AND LONGITUDE IS NOT NULL
        LIMIT 5000
    """
    loc_df = lowercase_df(session.sql(loc_query).to_pandas())
    st.subheader("📍 Flight Locations Map")
    if not loc_df.empty:
        fig_map = px.scatter_mapbox(loc_df, lat="latitude", lon="longitude",
                                    color="origin_country",
                                    zoom=1, height=500,
                                    mapbox_style="carto-positron")
        st.plotly_chart(fig_map, use_container_width=True)


    query = """
    SELECT ICAO24, CALLSIGN, ORIGIN_COUNTRY, LATITUDE, LONGITUDE,
           VELOCITY, BARO_ALTITUDE, VERTICAL_RATE
    FROM FLIGHT_DB.RADAR.FLIGHT_RADAR
    WHERE LATITUDE IS NOT NULL AND LONGITUDE IS NOT NULL
      AND VELOCITY IS NOT NULL AND BARO_ALTITUDE IS NOT NULL AND VERTICAL_RATE IS NOT NULL
    LIMIT 2000
"""
    df = lowercase_df(session.sql(query).to_pandas())

    if not df.empty:
    # Features for clustering
        features = df[["velocity", "baro_altitude", "vertical_rate"]].fillna(0)

    # Fit lightweight clustering
        kmeans = MiniBatchKMeans(n_clusters=3, random_state=42, batch_size=256)
        df["cluster"] = kmeans.fit_predict(features)

    # Compute distance to cluster center
        centers = kmeans.cluster_centers_
        df["distance"] = np.linalg.norm(features.values - centers[df["cluster"]], axis=1)

    # Flag anomalies as farthest 5%
        threshold = np.percentile(df["distance"], 95)
        df["anomaly"] = df["distance"] > threshold

    # Plot map with anomalies highlighted
        st.subheader("🌍 Flight Map with Cluster-Based Anomalies")
        fig = px.scatter_mapbox(
        df,
        lat="latitude",
        lon="longitude",
        color="anomaly",
        color_discrete_map={True: "red", False: "green"},
        hover_data=["icao24", "callsign", "origin_country", "velocity", "baro_altitude", "vertical_rate", "distance"],
        zoom=1,
        height=600,
        mapbox_style="carto-positron"
        )
        st.plotly_chart(fig, use_container_width=True, key="cluster_map")

    # Show anomaly table
        anomalies = df[df["anomaly"]]
        if not anomalies.empty:
            st.subheader(" Anomalous Flights (Cluster Distance)")
            st.dataframe(
                anomalies[["icao24", "callsign", "origin_country", "velocity", "baro_altitude", "vertical_rate", "distance"]],
                use_container_width=True
        )
        else:
            st.info("No anomalies detected right now.")
else:
    st.info("No flight data available for anomaly detection.")


