import streamlit as st
from PIL import Image, ImageOps
import numpy as np
import io
import base64
from model_utils import load_or_train_model, preprocess_pil_image
from streamlit_drawable_canvas import st_canvas

st.set_page_config(page_title="🤖 MNIST Chatbot (Interactive)", layout="wide")
st.title("🤖 MNIST Visual Chatbot — Interactive Chat Style")
st.write("Draw a digit or upload an image. The chatbot will respond with its prediction and confidence.")

model = load_or_train_model()

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "bot", "text": "Hello! Upload or draw a digit (0-9). I will try to guess it."}
    ]

def add_user_message(text):
    st.session_state.messages.append({"role": "user", "text": text})

def add_bot_message(text):
    st.session_state.messages.append({"role": "bot", "text": text})

# Layout: left = input, right = chat
left, right = st.columns([1,1])

with left:
    st.subheader("Input")
    uploaded = st.file_uploader("📤 Upload a digit image (png/jpg)", type=["png","jpg","jpeg"])
    st.markdown("**Or draw below (white stroke on black background recommended):**")
    canvas_result = st_canvas(
        fill_color="rgba(255, 255, 255, 1)",  # white
        stroke_width=12,
        stroke_color="#ffffff",
        background_color="#000000",
        height=250,
        width=250,
        drawing_mode="freedraw",
        key="canvas"
    )
    predict_btn = st.button("Predict")

with right:
    st.subheader("Conversation")
    for msg in st.session_state.messages:
        if msg["role"] == "bot":
            st.markdown(f"**🤖 Bot:** {msg['text']}")
        else:
            st.markdown(f"**You:** {msg['text']}")

def image_from_canvas(canvas_obj):
    if canvas_obj is None:
        return None
    img_data = None
    if isinstance(canvas_obj.image_data, (bytes, bytearray)):
        # sometimes returns bytes
        img_data = canvas_obj.image_data
    else:
        # numpy array (H,W,4)
        arr = canvas_obj.image_data
        if arr is None:
            return None
        # convert to PIL Image
        img = Image.fromarray(arr.astype('uint8'), 'RGBA').convert('L')
        return img
    if img_data:
        try:
            return Image.open(io.BytesIO(img_data)).convert('L')
        except:
            return None
    return None

def handle_prediction(pil_img):
    arr, preview = preprocess_pil_image(pil_img)
    preds = model.predict(arr)
    digit = int(np.argmax(preds[0]))
    conf = float(np.max(preds[0])) * 100.0
    add_bot_message(f"I think the digit is **{digit}** with **{conf:.2f}%** confidence.")
    # show processed preview
    st.image(preview.resize((140,140)), caption="Processed (28x28)", width=140)
    # show distribution chart
    probs = {str(i): float(preds[0][i]) for i in range(10)}
    st.bar_chart([probs])

# On Predict
if predict_btn:
    pil_img = None
    if uploaded:
        pil_img = Image.open(uploaded).convert("L")
        add_user_message("Uploaded an image.")
    else:
        pil_img = image_from_canvas(canvas_result)
        if pil_img:
            add_user_message("I drew a digit on the canvas.")
    if pil_img is None:
        add_bot_message("No image found. Please upload a PNG/JPG or draw on the canvas.")
    else:
        handle_prediction(pil_img)
