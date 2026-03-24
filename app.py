import streamlit as st
import cv2
import numpy as np
from PIL import Image
import requests

st.set_page_config(page_title="OpenCV Streamlit Demo", layout="centered")

st.title("👁️ Computer Vision with Streamlit")
st.write("Streamlit is great for traditional ML use cases like computer vision. Here's an example of live edge detection using OpenCV.") 

with st.sidebar:
    st.header("⚙️ Edge Detection Settings")
    st.write("Adjust the thresholds to see the edges change in real-time.")
    
    min_threshold = st.slider("Min Threshold", min_value=0, max_value=500, value=100)
    max_threshold = st.slider("Max Threshold", min_value=0, max_value=500, value=200)

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
else:
    image = Image.open(requests.get("https://picsum.photos/600/400", stream=True).raw)

img_array = np.array(image)

edges = cv2.Canny(img_array, min_threshold, max_threshold)

tab1, tab2 = st.tabs(["Detected Edges", "Original Image"])

with tab1:
    st.image(edges, use_container_width=True, caption=f"Canny Edges (Min: {min_threshold}, Max: {max_threshold})")
with tab2:
    st.image(image, use_container_width=True, caption="Original Image")