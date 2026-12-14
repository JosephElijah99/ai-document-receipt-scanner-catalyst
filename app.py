import os
import io

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image

# Load GEMINI_API_KEY from our .env file
load_dotenv()
API_KEY = os.environ.get("GEMINI_API_KEY")

# Setting our page configuration
st.set_page_config(page_title="AI Scanner", layout="wide")

client = None
if API_KEY:
    client = genai.Client(api_key=API_KEY)
else:
    st.error("GEMINI_API_KEY is not set. add it to a .env file or environment variables.")

st.title("AI Document and Receipt Scanner")
st.write("Upload a photo of a receipt or handwritten note and watch the AI organize it")

left_col, right_col = st.columns([1,1])

AI_PROMPT = """
You are a help assistant. Look at this image of a receipt or not.
1. make a clean markdown table of all the items, qantities, etc.
If there are any handwriting, do best to read it
"""

FORMAT_TO_MIME = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
}

image_bytes = None
mime_type = None

with left_col:
    st.subheader("Upload Photo")
    uploaded_file = st.file_uploader("Drop your receipt image here...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="your Uploaded Document", width=400)

        save_format = image.format if image.format in FORMAT_TO_MIME else "JPEG"
        mime_type = FORMAT_TO_MIME[save_format]

        img_byte_arr = io.BytesIO()
        # Converting to RGB first
        if save_format == "JPEG" and image.mode in ("RGBA", "p"):
            image = image.convert("RGB")
        image.save(img_byte_arr, format=save_format)
        image_bytes = img_byte_arr.getvalue()

with right_col:
    st.subheader("Organized Data")

    if uploaded_file is not None:
        if st.button("Let Ai Read It!", type="primary", disabled=client is None):
            with st.spinner("AI is thinking..."):
                try:
                    response = client.models.generate_content(
                        model="gemini-3.6-flash",
                        contents=[
                            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                            AI_PROMPT,
                        ],
                    )
                    st.success("Done!")
                    st.markdown(response.text)
                except Exception as e:
                    st.error(f"Something went wrong: {e}")
    else:
        st.info("Waiting for yo to upload an image on the left!")