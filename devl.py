
#  Import required libraries
import requests
import pandas as pd
from datetime import datetime, timezone
import time
import snowflake.connector
from snowflake.connector.pandas_tools import write_pandas


url = "https://opensky-network.org/api/states/all"
columns = [
    "icao24", "callsign", "origin_country", "time_position", "last_contact",
    "longitude", "latitude", "baro_altitude", "on_ground", "velocity",
    "heading", "vertical_rate", "geo_altitude", "squawk", "spi",
    "position_source", "category"
]

#  Connect to Snowflake
conn = snowflake.connector.connect(
    user="",
    password="",
    account="",
    warehouse="COMPUTE_WH",
    database="FLIGHT_DB",
    schema="PUBLIC",
    role="ACCOUNTADMIN"
)


def fetch_flight_data():
    response = requests.get(url)
    if response.status_code != 200:
        print(f" API request failed with status code {response.status_code}")
        return None

    states = response.json().get("states", [])
    if not states:
        print(" No flight data returned.")
        return None

    df = pd.DataFrame(states, columns=columns)
    df["timestamp"] = datetime.now(timezone.utc)

    # Convert time fields
    for col in ["time_position", "last_contact"]:
        df[col] = pd.to_datetime(df[col], unit="s", errors="coerce")

    # Drop rows missing key fields
    df.dropna(subset=["callsign", "latitude", "longitude"], inplace=True)

    # Filter out low altitude flights
    df = df[df["baro_altitude"] > 1000]

    # Reset index and standardize column names
    df.reset_index(drop=True, inplace=True)
    df.columns = [col.upper() for col in df.columns]

    # Fix boolean columns
    df["ON_GROUND"] = df["ON_GROUND"].apply(lambda x: bool(int(x)) if str(x).isdigit() else bool(x))
    df["SPI"] = df["SPI"].apply(lambda x: bool(int(x)) if str(x).isdigit() else bool(x))

    # Fix integer columns
    df["POSITION_SOURCE"] = pd.to_numeric(df["POSITION_SOURCE"], errors="coerce").fillna(0).astype(int)
    df["CATEGORY"] = pd.to_numeric(df["CATEGORY"], errors="coerce").fillna(0).astype(int)

    return df

#  Continuous ingestion loop
print(" Starting live flight data upload every 10 seconds...\n")

try:
    while True:
        df = fetch_flight_data()
        if df is not None:
            success, nchunks, nrows, _ = write_pandas(
                conn,
                df,
                table_name='FLIGHT_RADAR',
                schema='RADAR',
                database='FLIGHT_DB',
                overwrite=False,
                use_logical_type=True
            )
            print(f" Uploaded {nrows} rows at {datetime.now().strftime('%H:%M:%S')}")
        else:
            print("No data ingested.")

        time.sleep(10)

except KeyboardInterrupt:
    print("\n Ingestion stopped by user.")