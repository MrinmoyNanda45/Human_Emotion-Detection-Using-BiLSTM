import streamlit as st
import tensorflow as tf
import pickle
import numpy as np
import pandas as pd
import altair as alt
import re
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ======================================================
# PAGE CONFIG
# ======================================================
st.set_page_config(
    page_title="Emotion Classifier | BiLSTM",
    page_icon="🎭",
    layout="centered"
)

# ======================================================
# CUSTOM UI STYLE
# ======================================================
st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
.block-container {
    padding-top: 2rem;
}
h1, h2 {
    text-align: center;
}
.result-box {
    background-color: #1c1f26;
    padding: 1.4rem;
    border-radius: 14px;
    margin-top: 1rem;
}
</style>
""", unsafe_allow_html=True)

# ======================================================
# TITLE
# ======================================================
st.markdown("""
<h1>🎭 Emotion Detection System</h1>
<p style='text-align:center;color:gray;'>
Deep Learning (BiLSTM)
</p>
""", unsafe_allow_html=True)

# ======================================================
# LOAD DL ARTIFACTS
# ======================================================
@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("bilstm_emotion_model.keras", compile=False)

    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    with open("label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)

    with open("max_len.pkl", "rb") as f:
        max_len = pickle.load(f)

    return model, tokenizer, label_encoder, max_len


bilstm_model, tokenizer, label_encoder, MAX_LEN = load_artifacts()

# ======================================================
# TEXT CLEANING
# ======================================================
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return text.strip()

# ======================================================
# PREDICTION FUNCTION
# ======================================================
def predict_emotion(text):
    text = clean_text(text)
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post")

    probs = bilstm_model.predict(padded, verbose=0)[0]
    idx = np.argmax(probs)

    emotion = label_encoder.inverse_transform([idx])[0]
    confidence = probs[idx]

    return emotion, confidence, probs, label_encoder.classes_

# ======================================================
# SIDEBAR INFO
# ======================================================
st.sidebar.header("📌 Model Info")
st.sidebar.markdown("""
- **Architecture:** BiLSTM  
- **Metric Focus:** Macro-F1  
- **Use Case:** Emotion Classification  
- **Deployment:** Streamlit + Hugging Face  
""")

# ======================================================
# USER INPUT
# ======================================================
user_text = st.text_area(
    "✍️ Enter an emotional sentence",
    placeholder="I feel lonely and tired but trying to stay positive...",
    height=120
)

predict_btn = st.button("🔍 Predict Emotion")

# ======================================================
# OUTPUT
# ======================================================
if predict_btn and user_text.strip():

    with st.spinner("Analyzing emotions..."):
        emotion, confidence, probs, labels = predict_emotion(user_text)

    # RESULT CARD
    st.markdown(f"""
    <div class="result-box">
        <h2>🎯 Predicted Emotion</h2>
        <h1 style="color:#4ade80;">{emotion}</h1>
        <p style="text-align:center;">Confidence: <b>{confidence:.2%}</b></p>
    </div>
    """, unsafe_allow_html=True)

    # ======================================================
    # PROBABILITY BAR CHART
    # ======================================================
    prob_df = pd.DataFrame({
        "Emotion": labels,
        "Probability": probs
    }).sort_values("Probability", ascending=False)

    chart = alt.Chart(prob_df).mark_bar(
        cornerRadiusTopLeft=8,
        cornerRadiusTopRight=8
    ).encode(
        x=alt.X("Emotion:N", sort="-y"),
        y=alt.Y("Probability:Q"),
        color=alt.Color("Emotion:N", legend=None),
        tooltip=[
            alt.Tooltip("Emotion:N"),
            alt.Tooltip("Probability:Q", format=".3f")
        ]
    ).properties(height=320)

    st.subheader("📊 Emotion Probability Distribution")
    st.altair_chart(chart, use_container_width=True)

    # ======================================================
    # EXPLANATION
    # ======================================================
    with st.expander("ℹ️ How to read this output"):
        st.markdown("""
        - Highest bar = model’s final prediction  
        - Similar bars = mixed emotions  
        - Model trained with **Early Stopping** to reduce overfitting  
        """)

elif predict_btn:
    st.warning("Please enter a sentence.")

# ======================================================
# FOOTER
# ======================================================
st.markdown("""
<hr>
<p style="text-align:center;color:gray;font-size:13px;">
Built with ❤️ using BiLSTM Deep Learning
</p>
""", unsafe_allow_html=True)
