"""
Airlines Data Analytics: Real-Time Flight Stream & Event-Time Alert Simulator
Simulates a live flight radar stream and computes streaming micro-batch window alerts.
"""

import os
import sys
import json
import time
import random
from datetime import datetime
import pandas as pd

STREAM_OUTPUT = "streaming/live_stream_state.json"
ALERTS_OUTPUT = "streaming/live_alerts.json"

def simulate_streaming_batch(batch_size=50, anomaly_chance=0.08):
    """
    Generate a live micro-batch of incoming flight radar packets.
    """
    carriers = ["AA", "DL", "UA", "WN", "B6", "AS", "NK"]
    airports = ["JFK", "ATL", "ORD", "DFW", "LAX", "SFO", "DEN", "BOS", "SEA", "MIA"]
    
    current_time_str = datetime.now().strftime("%H:%M:%S")
    batch = []
    alerts = []

    for _ in range(batch_size):
        carrier = random.choice(carriers)
        flight_num = random.randint(100, 999)
        orig = random.choice(airports)
        dest = random.choice([a for a in airports if a != orig])
        
        is_anomaly = (random.random() < anomaly_chance)
        
        if is_anomaly:
            anomaly_type = random.choice(["EXTREME_HOLD", "TARMAC_TRAP", "SEVERE_DELAY"])
            if anomaly_type == "EXTREME_HOLD":
                dep_delay = random.randint(10, 30)
                arr_delay = random.randint(180, 350)
                taxi_out = random.randint(15, 30)
                reason = f"Severe In-Flight Holding / Diversion ({arr_delay}m delay)"
            elif anomaly_type == "TARMAC_TRAP":
                dep_delay = random.randint(20, 60)
                arr_delay = dep_delay + random.randint(70, 130)
                taxi_out = random.randint(75, 140)
                reason = f"FAA Tarmac Rule Breach: Excessive Taxi-Out ({taxi_out}m)"
            else:
                dep_delay = random.randint(200, 420)
                arr_delay = dep_delay + random.randint(-10, 20)
                taxi_out = random.randint(20, 40)
                reason = f"Catastrophic Carrier Departure Delay ({dep_delay}m)"
                
            severity = "CRITICAL" if arr_delay > 200 else "HIGH"
            
            alerts.append({
                "Timestamp": current_time_str,
                "Flight": f"{carrier} {flight_num}",
                "Route": f"{orig} ➔ {dest}",
                "ArrDelay": arr_delay,
                "TaxiOut": taxi_out,
                "Severity": severity,
                "Reason": reason
            })
        else:
            dep_delay = max(-10, int(random.gauss(5, 12)))
            arr_delay = max(-15, dep_delay + int(random.gauss(0, 8)))
            taxi_out = max(8, min(35, int(random.gauss(16, 4))))
            severity = "NORMAL"
            reason = "On-Time Operations"

        batch.append({
            "Timestamp": current_time_str,
            "Flight": f"{carrier} {flight_num}",
            "Origin": orig,
            "Dest": dest,
            "DepDelay": dep_delay,
            "ArrDelay": arr_delay,
            "TaxiOut": taxi_out,
            "Severity": severity,
            "Reason": reason
        })

    # Save state
    os.makedirs(os.path.dirname(STREAM_OUTPUT), exist_ok=True)
    with open(STREAM_OUTPUT, "w") as f:
        json.dump({
            "Latest_Batch_Time": current_time_str,
            "Batch_Size": batch_size,
            "Anomalies_In_Batch": len(alerts),
            "Recent_Flights": batch[:15]
        }, f, indent=4)

    # Append alerts
    existing_alerts = []
    if os.path.exists(ALERTS_OUTPUT):
        try:
            with open(ALERTS_OUTPUT, "r") as f:
                existing_alerts = json.load(f)
        except Exception:
            existing_alerts = []
            
    all_alerts = (alerts + existing_alerts)[:50] # Keep latest 50
    with open(ALERTS_OUTPUT, "w") as f:
        json.dump(all_alerts, f, indent=4)

    return batch, alerts

if __name__ == "__main__":
    print("Generating simulated streaming radar micro-batch...")
    b, a = simulate_streaming_batch(batch_size=50)
    print(f"Generated {len(b)} stream packets with {len(a)} real-time anomaly alerts.")
