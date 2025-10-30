# MNIST Visual Chatbot (Interactive Chat-Style)

This repository contains a Streamlit-based interactive chat-style chatbot that recognizes handwritten digits (0–9) using a Convolutional Neural Network (CNN) trained on MNIST.

## Features
- Draw a digit on a canvas or upload an image.
- Chat-style conversation: the bot replies with its prediction and confidence.
- Model trains automatically if a saved model is not present (saved as `mnist_cnn_v2.keras`).

## Quick start (local)
1. Clone the repo:
   ```
   git clone https://github.com/<your-username>/handwritten-digit-chatbot.git
   cd handwritten-digit-chatbot
   ```
2. Create virtual environment and install dependencies:
   ```
   python -m venv venv
   source venv/bin/activate   # Linux / macOS
   venv\Scripts\activate    # Windows
   pip install -r requirements.txt
   ```
3. Run the app:
   ```
   streamlit run app.py
   ```
4. Open the URL shown by Streamlit (usually http://localhost:8501).

## Notes
- Training runs for 12 epochs by default and may take several minutes. To speed up initial use, train the model in Colab and commit the saved model file or reduce epochs in `model_utils.py`.
- For deployment, use Streamlit Community Cloud or other cloud providers. If using Streamlit Cloud, push this repo to GitHub and create a new app selecting `app.py`.

## Files
- `app.py` - Streamlit application (chat UI).
- `model_utils.py` - Model building, training, and preprocessing helpers.
- `requirements.txt` - Python dependencies.
