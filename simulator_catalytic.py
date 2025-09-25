import streamlit as st
import numpy as np
import pandas as pd

st.set_page_config(page_title="Catalytic Converter Simulator", layout="centered")

st.title("🚗 Catalytic Converter Choking Simulator")
st.markdown("""
This simulator demonstrates how choking of the **catalytic converter** affects related engine sensor values.
Move the slider to simulate choking severity (0% = healthy, 100% = fully clogged).
""")

# -----------------------------
# Corrected Baseline (healthy engine) values from dataset summary
# -----------------------------
baseline = {
    "CATALYST_TEMPERATURE_BANK1_SENSOR1": 378,  # mean ~378
    "CATALYST_TEMPERATURE_BANK1_SENSOR2": 78,   # mean ~78 (corrected)
    "ENGINE_LOAD": 74,                          # mean ~74
    "INTAKE_MANIFOLD_PRESSURE": 40,             # mean ~39
    "THROTTLE": 32,                             # mean ~32
    "LONG_TERM_FUEL_TRIM_BANK_1": 0.1,          # mean ~0.1
    "SHORT_TERM_FUEL_TRIM_BANK_1": 29,          # mean ~29
    "ENGINE_RPM": 273                           # mean ~273
}

# -----------------------------
# User input (slider)
# -----------------------------
choke_pct = st.slider(
    "Choking Severity (%)", 
    min_value=0, max_value=100, value=0, step=1
)
c = choke_pct / 100.0

# -----------------------------
# Physics-inspired two-mode logic
# -----------------------------
def simulate_catalytic_choke(baseline, c):
    """Simulate catalytic converter choking effects with two-mode logic."""
    sensors = {}

    if c <= 0.2:
        # Normal case — keep values in healthy range
        for key, base_val in baseline.items():
            sensors[key] = base_val + np.random.normal(0, 0.01 * base_val)  # tiny jitter
    else:
        # Abnormal case — apply physics-inspired drift
        sensors["CATALYST_TEMPERATURE_BANK1_SENSOR1"] = baseline["CATALYST_TEMPERATURE_BANK1_SENSOR1"] + 200 * (c**1.3)
        sensors["CATALYST_TEMPERATURE_BANK1_SENSOR2"] = baseline["CATALYST_TEMPERATURE_BANK1_SENSOR2"] + 150 * (c**1.3)

        sensors["ENGINE_LOAD"] = baseline["ENGINE_LOAD"] - 30 * c
        sensors["INTAKE_MANIFOLD_PRESSURE"] = baseline["INTAKE_MANIFOLD_PRESSURE"] - 15 * (c**1.1)
        sensors["THROTTLE"] = baseline["THROTTLE"] + 20 * c

        drift_sign = np.random.choice([-1, 1])
        sensors["LONG_TERM_FUEL_TRIM_BANK_1"] = baseline["LONG_TERM_FUEL_TRIM_BANK_1"] + drift_sign * 10 * (c**1.2)
        sensors["SHORT_TERM_FUEL_TRIM_BANK_1"] = baseline["SHORT_TERM_FUEL_TRIM_BANK_1"] + drift_sign * 20 * (c**1.2)

        sensors["ENGINE_RPM"] = baseline["ENGINE_RPM"] + np.random.normal(0, 50 * c)

    return sensors

simulated = simulate_catalytic_choke(baseline, c)

# -----------------------------
# Display results
# -----------------------------
st.subheader("📊 Simulated Sensor Outputs")

df = pd.DataFrame(simulated, index=["Simulated Values"]).T
df.columns = ["Value"]
st.dataframe(df.style.format("{:.2f}"))

# -----------------------------
# Severity stage mapping
# -----------------------------
st.subheader("📝 Diagnostic Narrative")

if choke_pct <= 20:
    st.success("Normal: Catalytic converter is healthy. All sensor values remain within dataset ranges.")
elif choke_pct <= 40:
    st.info("Mild: Catalyst temps slightly high, intake pressure dropping. Early restriction signs. Inspection recommended.")
elif choke_pct <= 60:
    st.warning("Moderate: Temps elevated, engine load decreasing, throttle demand rising. Performance loss noticeable.")
elif choke_pct <= 80:
    st.error("Severe: Major restriction. ECU struggling to maintain AFR, engine unstable. Immediate attention advised.")
else:
    st.error("Failed: Catalytic converter likely clogged beyond safe operation. Replacement required urgently.")

# Footer
st.markdown("---")
st.caption("This simulator uses dataset-derived baselines with physics-inspired drift. Normal = within dataset, anomalies go beyond.")
