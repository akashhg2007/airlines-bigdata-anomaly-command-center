"""
Airlines Data Analytics: Dataset Generator & BTS Simulator
Generates high-fidelity, realistic airline flight datasets adhering strictly
to the U.S. Bureau of Transportation Statistics (BTS) On-Time Performance schema.

Includes realistic operational distributions:
- Major carrier codes (AA, DL, UA, WN, B6, AS, NK)
- Hub airport routes with realistic distances and flight durations
- Normal log-normal flight delay distributions
- Cancellations with categorical codes (Carrier, Weather, NAS)
- Ground-truth seeded anomalies (extreme delays, taxi delays, ground stops)
"""

import os
import sys
import argparse
import random
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

# Airline Carriers (IATA code, Full Name)
AIRLINES = [
    ("AA", "American Airlines Inc."),
    ("DL", "Delta Air Lines Inc."),
    ("UA", "United Airlines Inc."),
    ("WN", "Southwest Airlines Co."),
    ("B6", "JetBlue Airways"),
    ("AS", "Alaska Airlines Inc."),
    ("NK", "Spirit Airlines"),
]

# Major Airport Hubs with coordinates (approx distance calculation)
AIRPORTS = {
    "JFK": {"city": "New York, NY", "lat": 40.6413, "lon": -73.7781},
    "ATL": {"city": "Atlanta, GA", "lat": 33.6407, "lon": -84.4277},
    "ORD": {"city": "Chicago, IL", "lat": 41.9742, "lon": -87.9073},
    "DFW": {"city": "Dallas/Fort Worth, TX", "lat": 32.8998, "lon": -97.0403},
    "LAX": {"city": "Los Angeles, CA", "lat": 33.9416, "lon": -118.4085},
    "SFO": {"city": "San Francisco, CA", "lat": 37.6213, "lon": -122.3790},
    "DEN": {"city": "Denver, CO", "lat": 39.8561, "lon": -104.6737},
    "BOS": {"city": "Boston, MA", "lat": 42.3656, "lon": -71.0096},
    "SEA": {"city": "Seattle, WA", "lat": 47.4502, "lon": -122.3088},
    "MIA": {"city": "Miami, FL", "lat": 25.7959, "lon": -80.2870},
}

def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate approximate great circle distance in miles."""
    r = 3958.8  # Earth radius in miles
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    delta_phi = np.radians(lat2 - lat1)
    delta_lambda = np.radians(lon2 - lon1)
    a = np.sin(delta_phi / 2.0)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2.0)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return int(r * c)

def generate_flights(num_records=50000, start_date="2026-01-01", days=30, anomaly_rate=0.02, seed=42):
    """
    Generate realistic airline flight records conforming to BTS schema.
    """
    np.random.seed(seed)
    random.seed(seed)

    airport_keys = list(AIRPORTS.keys())
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")

    records = []
    print(f"Generating {num_records:,} airline records (anomaly rate: {anomaly_rate*100:.1f}%)...")

    # Precalculate route distances
    routes = {}
    for orig in airport_keys:
        for dest in airport_keys:
            if orig != dest:
                d = haversine_distance(
                    AIRPORTS[orig]["lat"], AIRPORTS[orig]["lon"],
                    AIRPORTS[dest]["lat"], AIRPORTS[dest]["lon"]
                )
                routes[(orig, dest)] = d

    route_list = list(routes.keys())

    for i in range(num_records):
        carrier, carrier_name = random.choice(AIRLINES)
        flight_num = random.randint(100, 4999)
        tail_num = f"N{random.randint(100, 999)}{carrier}"
        
        orig, dest = random.choice(route_list)
        dist = routes[(orig, dest)]
        
        # Flight schedule
        flight_day_offset = random.randint(0, days - 1)
        flight_date = start_dt + timedelta(days=flight_day_offset)
        flight_date_str = flight_date.strftime("%Y-%m-%d")

        sched_dep_hour = random.randint(5, 22)
        sched_dep_min = random.choice([0, 15, 30, 45])
        crs_dep_time = sched_dep_hour * 100 + sched_dep_min

        # Scheduled duration: ~500 mph + 30 mins taxi/takeoff
        crs_elapsed_time = int((dist / 500.0) * 60 + 35)
        sched_arr_dt = flight_date + timedelta(hours=sched_dep_hour, minutes=sched_dep_min + crs_elapsed_time)
        crs_arr_time = sched_arr_dt.hour * 100 + sched_arr_dt.minute

        # Determine if this flight is an anomaly (or cancelled/diverted)
        is_anomaly = (np.random.rand() < anomaly_rate)
        is_cancelled = (np.random.rand() < 0.015) if not is_anomaly else False
        is_diverted = (np.random.rand() < 0.003) if not is_anomaly else False

        if is_cancelled:
            cancelled = 1
            diverted = 0
            cancellation_code = random.choice(["A", "B", "C"])
            dep_time = np.nan
            dep_delay = np.nan
            taxi_out = np.nan
            arr_time = np.nan
            arr_delay = np.nan
            actual_elapsed_time = np.nan
            air_time = np.nan
            carrier_delay = np.nan
            weather_delay = np.nan
            nas_delay = np.nan
            security_delay = np.nan
            late_aircraft_delay = np.nan
            ground_truth_label = "CANCELLED"
        elif is_diverted:
            cancelled = 0
            diverted = 1
            cancellation_code = ""
            dep_delay = max(-10, int(np.random.normal(5, 10)))
            dep_time = (sched_dep_hour * 100 + sched_dep_min + dep_delay) % 2400
            taxi_out = random.randint(12, 28)
            actual_elapsed_time = int(crs_elapsed_time * 1.5)
            arr_time = np.nan
            arr_delay = np.nan
            air_time = actual_elapsed_time - taxi_out - 10
            carrier_delay = np.nan
            weather_delay = np.nan
            nas_delay = np.nan
            security_delay = np.nan
            late_aircraft_delay = np.nan
            ground_truth_label = "DIVERTED"
        else:
            cancelled = 0
            diverted = 0
            cancellation_code = ""

            if is_anomaly:
                # 3 types of anomalies:
                # Type 1: Extreme delay (200 - 450 minutes)
                # Type 2: Extreme taxi-out time (80 - 150 minutes)
                # Type 3: Disproportionate flight duration
                anomaly_flavor = random.choice(["EXTREME_DELAY", "TAXI_OUT_ANOMALY", "AIR_DURATION_ANOMALY"])
                
                if anomaly_flavor == "EXTREME_DELAY":
                    dep_delay = int(np.random.uniform(180, 420))
                    taxi_out = random.randint(15, 35)
                    actual_elapsed_time = crs_elapsed_time + random.randint(-10, 20)
                    arr_delay = dep_delay + (actual_elapsed_time - crs_elapsed_time)
                    carrier_delay = int(dep_delay * 0.7)
                    weather_delay = int(dep_delay * 0.3)
                    nas_delay = 0
                    security_delay = 0
                    late_aircraft_delay = 0
                    ground_truth_label = "ANOMALY_EXTREME_DELAY"
                elif anomaly_flavor == "TAXI_OUT_ANOMALY":
                    dep_delay = random.randint(10, 40)
                    taxi_out = random.randint(75, 160)  # Abnormal tarmac delay!
                    actual_elapsed_time = crs_elapsed_time + taxi_out
                    arr_delay = dep_delay + (actual_elapsed_time - crs_elapsed_time)
                    carrier_delay = 10
                    weather_delay = 0
                    nas_delay = taxi_out
                    security_delay = 0
                    late_aircraft_delay = 0
                    ground_truth_label = "ANOMALY_TAXI_OUT"
                else:
                    dep_delay = random.randint(0, 30)
                    taxi_out = random.randint(12, 25)
                    # Airborne holding pattern or detour
                    actual_elapsed_time = int(crs_elapsed_time * 2.2)
                    arr_delay = dep_delay + (actual_elapsed_time - crs_elapsed_time)
                    carrier_delay = 0
                    weather_delay = int(arr_delay * 0.8)
                    nas_delay = int(arr_delay * 0.2)
                    security_delay = 0
                    late_aircraft_delay = 0
                    ground_truth_label = "ANOMALY_AIR_DETOUR"
            else:
                # Normal operational distribution: ~75% on time (-10 to +15 min delay), ~25% mild delay
                if np.random.rand() < 0.75:
                    dep_delay = int(np.random.normal(0, 8))
                else:
                    dep_delay = int(np.random.exponential(scale=20) + 15)
                
                dep_delay = max(-20, min(120, dep_delay))
                taxi_out = max(8, min(40, int(np.random.normal(16, 5))))
                
                # Elapsed time variation
                delta_time = int(np.random.normal(0, 7))
                actual_elapsed_time = max(30, crs_elapsed_time + delta_time)
                arr_delay = dep_delay + (actual_elapsed_time - crs_elapsed_time)

                if arr_delay > 15:
                    carrier_delay = int(arr_delay * 0.4)
                    late_aircraft_delay = int(arr_delay * 0.4)
                    nas_delay = int(arr_delay * 0.2)
                    weather_delay = 0
                    security_delay = 0
                else:
                    carrier_delay = 0
                    weather_delay = 0
                    nas_delay = 0
                    security_delay = 0
                    late_aircraft_delay = 0
                
                ground_truth_label = "NORMAL"

            air_time = max(20, actual_elapsed_time - taxi_out - 8)
            dep_time_calc = (sched_dep_hour * 60 + sched_dep_min + dep_delay) % 1440
            dep_time = (dep_time_calc // 60) * 100 + (dep_time_calc % 60)

            arr_time_calc = (dep_time_calc + actual_elapsed_time) % 1440
            arr_time = (arr_time_calc // 60) * 100 + (arr_time_calc % 60)

        records.append({
            "FlightDate": flight_date_str,
            "Airline": carrier,
            "AirlineName": carrier_name,
            "Flight_Number": flight_num,
            "Tail_Number": tail_num,
            "Origin": orig,
            "OriginCityName": AIRPORTS[orig]["city"],
            "Dest": dest,
            "DestCityName": AIRPORTS[dest]["city"],
            "CRSDepTime": crs_dep_time,
            "DepTime": dep_time,
            "DepDelay": dep_delay,
            "TaxiOut": taxi_out,
            "CRSArrTime": crs_arr_time,
            "ArrTime": arr_time,
            "ArrDelay": arr_delay,
            "Cancelled": cancelled,
            "CancellationCode": cancellation_code,
            "Diverted": diverted,
            "CRSElapsedTime": crs_elapsed_time,
            "ActualElapsedTime": actual_elapsed_time,
            "AirTime": air_time,
            "Distance": dist,
            "CarrierDelay": carrier_delay,
            "WeatherDelay": weather_delay,
            "NASDelay": nas_delay,
            "SecurityDelay": security_delay,
            "LateAircraftDelay": late_aircraft_delay,
            "GroundTruthLabel": ground_truth_label
        })

    df = pd.DataFrame(records)
    return df

def main():
    parser = argparse.ArgumentParser(description="Generate BTS Airline Dataset")
    parser.add_argument("--records", type=int, default=50000, help="Number of flight records to generate")
    parser.add_argument("--output", type=str, default="dataset/raw/flights_2026.csv", help="Output CSV path")
    parser.add_argument("--anomaly-rate", type=float, default=0.02, help="Proportion of synthetic anomalies")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df = generate_flights(num_records=args.records, anomaly_rate=args.anomaly_rate)
    df.to_csv(args.output, index=False)
    print(f"Successfully generated {len(df):,} flight records.")
    print(f"Saved to: {args.output}")
    print("\nSummary of GroundTruthLabel distribution:")
    print(df["GroundTruthLabel"].value_counts())

if __name__ == "__main__":
    main()
