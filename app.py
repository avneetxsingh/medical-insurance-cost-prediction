from base64 import b64encode
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Coverly | Insurance charges", page_icon="🛡️", layout="wide")
st.html(ROOT / "style.css")


@st.cache_resource
def load_model(path, modified):
    return joblib.load(path)


path = ROOT / "models" / "enhanced.joblib"
if not path.exists():
    st.error("Run python train_model.py in the project folder to generate the model.")
    st.stop()
model, stats = load_model(path, path.stat().st_mtime_ns)


def illustration(name):
    encoded = b64encode((ROOT / f"{name}.svg").read_bytes()).decode()
    return f'<img alt="" src="data:image/svg+xml;base64,{encoded}">'


def reset():
    st.session_state.update(age=35, bmi=26.5, children=1, region="Northeast",
                            sex="Female", smoker="No")


if "age" not in st.session_state:
    reset()

with st.container(key="nav"):
    brand, info = st.columns([4, 1], vertical_alignment="center")
    brand.html(f"""<div class="brand">{illustration("shield")}Coverly</div>""")
    with info:
        with st.popover("Model details", icon=":material/info:", width="stretch"):
            st.markdown("**Enhanced linear regression**")
            st.write("The model uses age, BMI, children, sex and region. It also uses age squared and BMI multiplied by a smoking indicator.")
            st.write(f"Of {stats['n']:,} unique records, {stats['test_n']} were held out for testing.")
            st.markdown(f"**Test R²** {stats['r2']:.3f}  \n**Mean absolute error** ${stats['mae']:,.0f}  \n**Root mean squared error** ${stats['rmse']:,.0f}")

st.html("""<div class="intro"><h1>Insurance cost estimator</h1>
<p>Explore how your profile affects predicted medical charges.</p></div>""")

left, right = st.columns([1, 1.05], gap="medium")
with left, st.container(key="profile"):
    title, button = st.columns([2, 1], vertical_alignment="center")
    title.html('<h2>Your profile</h2>')
    button.button("Reset", icon=":material/restart_alt:", on_click=reset, width="stretch")
    a, b = st.columns(2)
    a.number_input("Age", 18, 64, key="age")
    b.number_input("BMI", 15.96, 53.13, step=0.1, key="bmi",
                   help="Body mass index in kg/m². The dataset covers 15.96 to 53.13.")
    a, b = st.columns(2)
    a.number_input("Children", 0, 5, key="children")
    b.selectbox("Region", ["Northeast", "Northwest", "Southeast", "Southwest"], key="region")
    st.segmented_control("Sex", ["Female", "Male"], key="sex", required=True, width="stretch")
    st.segmented_control("Smoker", ["No", "Yes"], key="smoker", required=True, width="stretch")
    st.html('<div class="live"><i></i>Estimate updates automatically</div>')

s = st.session_state
row = pd.DataFrame([dict(age=s.age, sex=s.sex.lower(), bmi=s.bmi, children=s.children,
                         smoker=int(s.smoker == "Yes"), region=s.region.lower())])
estimate = float(model.predict(row)[0])
with right:
    scene = illustration("landscape")
    st.html(f"""<div class="hero">{scene}<div class="result">
    <div>Estimated medical charges</div><strong>${estimate:,.0f}</strong>
    <span>USD &nbsp;·&nbsp; Model prediction</span></div></div>""")
    bars = [("Your estimate", estimate), ("Dataset median", stats["median"]),
            ("Dataset average", stats["mean"])]
    scale = max(value for _, value in bars)
    chart = "".join(f"""<div class="bar"><div>{label}<b>${value:,.0f}</b></div>
        <div class="track"><div style="width:{value/scale:.3%}"></div></div></div>"""
        for label, value in bars)
    st.html(f"""<div class="comparison"><h2>How you compare</h2>
    <p>Based on {stats['n']:,} records in the insurance dataset</p>{chart}</div>""")

st.html(f"""<div class="note">For educational use only. Actual charges may vary.
The model's average absolute error on test data was ${stats['mae']:,.0f}.</div>""")

