"""Streamlit website. Run:  streamlit run app.py"""
import json

import streamlit as st

from utils.predictor import MODEL_DIR, load_model, read_image, recognize

st.set_page_config(page_title="Handwriting Recognition", page_icon="✍️", layout="wide")
st.markdown("""<style>
.hero{background:linear-gradient(135deg,#EAF5FD,#CFE8FA);border-radius:18px;padding:2.5rem;margin-bottom:1.5rem}
.hero h1{font-size:clamp(1.7rem,4vw,2.8rem);line-height:1.2;margin:0 0 .6rem}
.block-container{max-width:1050px}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the model...")
def get_model():
    return load_model()


def metrics():
    path = MODEL_DIR / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def cards(items):
    for col, (icon, title, text) in zip(st.columns(len(items)), items):
        with col.container(border=True):
            st.subheader(f"{icon} {title}")
            st.write(text)


def home():
    st.markdown("""<div class="hero"><h1>AI-Based Handwritten Character and Symbol Recognition System</h1>
    <p>Upload a photo of handwriting and get editable digital text, read by a Convolutional Neural Network.</p></div>""",
                unsafe_allow_html=True)
    if st.button("Start recognizing", type="primary"):
        st.switch_page(RECOGNITION)
    cards([("📤", "Upload", "Choose a PNG or JPG image of handwritten characters."),
           ("🧠", "Recognize", "The image is cleaned, split into characters and read by the CNN."),
           ("📋", "Reuse", "Copy the text or save it as a TXT file.")])


def recognition():
    st.title("Recognition")
    st.caption("Reads digits, English letters and + - ×. Write separate (not joined) characters.")
    if not (MODEL_DIR / "cnn.keras").exists():
        st.error("No trained model found. Run: python training/train.py")
        return
    st.session_state.setdefault("upload_id", 0)
    file = st.file_uploader("Handwritten image", type=["png", "jpg", "jpeg"],
                            key=f"upload{st.session_state.upload_id}")
    if not file:
        return
    threshold = st.slider("Minimum confidence (below this shows ?)", 0.2, 0.95, 0.5, 0.05)
    try:
        image = read_image(file.getvalue())
        left, right = st.columns(2)
        left.image(image, channels="BGR", caption="Uploaded image")
        with st.spinner("Reading..."):
            text, details, boxed = recognize(image, *get_model(), threshold)
        right.image(boxed, caption="Detected characters")
    except ValueError as error:
        st.error(str(error))
    except Exception as error:  # keep the site running and show what happened
        st.error(f"Recognition failed: {error}")
    else:
        st.subheader("Recognized text")
        st.code(text, language=None)  # has a built-in copy button
        st.caption("Use the copy icon at the top right of the box to copy the text.")
        st.download_button("⬇️ Download TXT", text, "recognized_text.txt", "text/plain")
        unsure = sum(d["Character"] == "?" for d in details)
        if unsure:
            st.warning(f"{unsure} character(s) were unclear and are shown as ?.")
        st.dataframe(details, hide_index=True)
    if st.button("Upload another image"):
        st.session_state.upload_id += 1
        st.rerun()


def about():
    st.title("About the project")
    st.write("The goal is to save typing time by converting handwritten characters into digital text.")
    cards([("🤖", "Deep learning", "Neural networks with many layers that learn patterns from examples."),
           ("🔍", "CNN", "Small filters slide over the image to find edges, curves and then whole shapes."),
           ("🛠️", "Technologies", "Python, TensorFlow/Keras, OpenCV, NumPy and Streamlit.")])
    st.subheader("Workflow")
    st.markdown("Upload → grayscale → noise removal → black and white → find characters → "
                "resize to 28×28 → normalize → CNN → text")
    m = metrics()
    if m:
        st.subheader("Measured performance")
        a, b, c = st.columns(3)
        a.metric("Test accuracy", f"{m['test_accuracy']:.1%}")
        b.metric("Classes", m["classes"])
        c.metric("Test images", f"{m['test_images']:,}")
        st.caption("Measured on dataset images. Accuracy on your own photos will usually be lower.")
        st.dataframe([{"Character": k, "Test accuracy (%)": round(v * 100, 1)}
                      for k, v in m["per_class"].items()], hide_index=True)


def help_page():
    st.title("Help")
    st.markdown("""
**How to use**
1. Write large, separate characters with a dark pen on plain white paper.
2. Take a straight, well-lit photo and crop it close to the writing.
3. Open **Recognition**, upload the PNG/JPG (up to 5 MB) and wait for the text.
4. Copy the text or download it as TXT. Press **Upload another image** to start again.

**Limitations**
- No joined (cursive) writing. Touching characters are read as one.
- Symbols supported: `+`, `-`, `×` only. `@ # $ % & ÷ =` are not supported yet.
- c i j k l m o p s u v w x y z share one class with their capital and are shown in capitals.
- Look-alikes such as `0/O`, `1/I/L`, `9/q/g`, `×/X` are often confused.
- Punctuation, ruled paper and tilted photos can cause errors.
""")


RECOGNITION = st.Page(recognition, title="Recognition", icon="🔎")
st.navigation([st.Page(home, title="Home", icon="🏠", default=True), RECOGNITION,
               st.Page(about, title="About", icon="ℹ️"), st.Page(help_page, title="Help", icon="❓")],
              position="top").run()
