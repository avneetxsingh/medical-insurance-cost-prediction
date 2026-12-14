from base64 import b64encode
import logging
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from train_model import train

ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger(__name__)
US_UNITS = "US (ft, lb)"
METRIC_UNITS = "Metric (cm, kg)"
CM_PER_INCH = 2.54
KG_PER_POUND = 0.45359237
MIN_BMI, MAX_BMI = 15.96, 53.13

st.set_page_config(page_title="Coverly | Insurance charges", page_icon="🛡️", layout="wide")
st.html(ROOT / "style.css")


@st.cache_resource
def load_model(path, modified_at):
    if modified_at is not None:
        return joblib.load(path)
    return train()


path = ROOT / "models" / "enhanced.joblib"
try:
    modified_at = path.stat().st_mtime_ns if path.exists() else None
    model, stats = load_model(path, modified_at)
except OSError:
    LOGGER.exception("Could not load the estimator")
    st.error("The estimator is temporarily unavailable. Refresh the page to try again.")
    st.stop()


def illustration(name):
    encoded = b64encode((ROOT / f"{name}.svg").read_bytes()).decode()
    return f'<img alt="" src="data:image/svg+xml;base64,{encoded}">'


s = st.session_state


def sync_measurement_fields():
    # Keep the stored measurements when switching units. Only round the display.
    if s.units == US_UNITS:
        tenths = round(s.height_cm / CM_PER_INCH * 10)
        feet, remaining_tenths = divmod(tenths, 120)
        s.update(height_feet=feet, height_inches=remaining_tenths / 10,
                 weight_lb=round(s.weight_kg / KG_PER_POUND, 1))
    else:
        s.update(height_metric=round(s.height_cm, 1), weight_metric=round(s.weight_kg, 1))


def save_height():
    if s.units == US_UNITS:
        s.height_cm = (12 * s.height_feet + s.height_inches) * CM_PER_INCH
    else:
        s.height_cm = s.height_metric


def save_weight():
    if s.units == US_UNITS:
        s.weight_kg = s.weight_lb * KG_PER_POUND
    else:
        s.weight_kg = s.weight_metric


def reset():
    s.update(age=35, children=1, region="Northeast", sex="Female", smoker="No",
             height_cm=67 * CM_PER_INCH, weight_kg=169 * KG_PER_POUND)
    sync_measurement_fields()


if "units" not in s:
    s.units = US_UNITS
if "height_cm" not in s:
    reset()

height_m = s.height_cm / 100
measurement_error = None
bmi = None
if height_m <= 0 or s.weight_kg <= 0:
    measurement_error = "Enter a height and weight greater than zero to see your estimate."
else:
    bmi = s.weight_kg / height_m / height_m
    if not MIN_BMI <= bmi <= MAX_BMI:
        measurement_error = ("This height and weight combination is outside the range "
                             "we can estimate. Check your measurements and units.")

with st.container(key="nav"):
    st.html(f"""<div class="brand">{illustration("shield")}Coverly</div>""")

st.html("""<div class="intro"><h1>Insurance cost estimator</h1>
<p>See an estimate of medical charges based on your profile.</p></div>""")

left, right = st.columns([1, 1.05], gap="medium")
with left, st.container(key="profile"):
    title, button = st.columns([2, 1], vertical_alignment="center")
    title.html('<h2>Your profile</h2>')
    button.button("Reset", icon=":material/restart_alt:", on_click=reset, width="stretch")
    a, b = st.columns(2)
    a.number_input("Age", 18, 64, key="age", help="Estimates are available for ages 18 to 64.")
    b.number_input("Children", 0, 5, key="children")
    st.segmented_control("Measurement units", [US_UNITS, METRIC_UNITS], key="units",
                         required=True, width="stretch", on_change=sync_measurement_fields)
    if s.units == US_UNITS:
        feet, inches, weight = st.columns(3)
        feet.number_input("Height (ft)", min_value=0, key="height_feet", on_change=save_height)
        inches.number_input("Height (in)", 0.0, 11.9, step=0.5, format="%.1f",
                            key="height_inches", on_change=save_height)
        weight.number_input("Weight (lb)", min_value=0.0, step=1.0, format="%.1f",
                            key="weight_lb", on_change=save_weight)
    else:
        height, weight = st.columns(2)
        height.number_input("Height (cm)", min_value=0.0, step=1.0, format="%.1f",
                            key="height_metric", on_change=save_height)
        weight.number_input("Weight (kg)", min_value=0.0, step=1.0, format="%.1f",
                            key="weight_metric", on_change=save_weight)
    if measurement_error:
        st.warning(measurement_error)
    a, b = st.columns(2)
    a.selectbox("Sex", ["Female", "Male"], key="sex")
    b.selectbox("Region", ["Northeast", "Northwest", "Southeast", "Southwest"], key="region")
    st.segmented_control("Do you smoke?", ["No", "Yes"], key="smoker", required=True, width="stretch")
    st.html('<div class="live"><i></i>Estimate updates automatically</div>')

with right:
    scene = illustration("landscape")
    if measurement_error:
        st.html(f"""<div class="hero">{scene}<div class="result" aria-live="polite">
        <div>Estimate unavailable</div></div></div>""")
    else:
        row = pd.DataFrame([dict(age=s.age, sex=s.sex.lower(), bmi=bmi, children=s.children,
                                 smoker=int(s.smoker == "Yes"), region=s.region.lower())])
        estimate = float(model.predict(row)[0])
        st.html(f"""<div class="hero">{scene}<div class="result" aria-live="polite">
        <div>Estimated medical charges</div><strong>${estimate:,.0f}</strong>
        <span>USD</span></div></div>""")
        bars = [("Your estimate", estimate), ("Median charge", stats["median"]),
                ("Average charge", stats["mean"])]
        scale = max(value for _, value in bars)
        chart = "".join(f"""<div class="bar"><div>{label}<b>${value:,.0f}</b></div>
            <div class="track"><div style="width:{value/scale:.3%}"></div></div></div>"""
            for label, value in bars)
        st.html(f"""<div class="comparison"><h2>How you compare</h2>
        <p>Based on {stats['n']:,} records in the insurance dataset</p>{chart}</div>""")

st.html("""<div class="note">For educational use only. Actual charges may vary.</div>""")

