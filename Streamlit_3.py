import streamlit as st
import pandas as pd
import requests
from io import BytesIO
from PIL import Image
import numpy as np
from skimage import exposure
import matplotlib.pyplot as plt

st.set_page_config(page_title="Galaxy Classifier", layout="wide")
st.title("Galaxy Barred/Unbarred Classification")

TEXT_COLUMNS = ['image_url', 'model_url', 'residual_url', 'classification']

def prepare(df):
    # FIX 1: make the URL and classification columns text. Empty columns in a CSV are read as
    # float NaN, and pandas >= 3 refuses to write text into them (the app crashed with a TypeError).
    for col in TEXT_COLUMNS:
        if col not in df.columns:
            df[col] = ''
        df[col] = df[col].fillna('').astype(str)
    return df

# Initialize session state for galaxy index
if 'idx' not in st.session_state:
    st.session_state.idx = 0

# File uploader
if 'df' not in st.session_state:
    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
    if uploaded_file:
        st.session_state.df = prepare(pd.read_csv(uploaded_file))
else:
    uploaded_file = None

st.sidebar.header("Settings")
cutout_base = 'https://www.legacysurvey.org/viewer/jpeg-cutout'
zoom = st.sidebar.slider("Zoom level", min_value=5, max_value=20, value=10)
size = st.sidebar.slider("Image size (px)", min_value=128, max_value=512, step=64, value=256)

layers = {
    'Data': 'ls-dr10',
    'Model': 'ls-dr10-model',
    'Residual': 'ls-dr10-resid'
}

stretch_type = st.sidebar.selectbox("Image Stretch:", ['none', 'log', 'asinh'], index=1)
show_crop = st.sidebar.checkbox("Show Center Zoom-In", value=False)

cmap_choice = st.sidebar.selectbox("Color Map for Data/Model", ['gray', 'viridis', 'hot', 'cool', 'plasma', 'magma', 'cividis'])

# FIX 2: download each cutout once and keep it, with a time limit. Streamlit reruns the whole script on
# every click, so without the cache every classification click downloaded all three images again.
@st.cache_data(show_spinner="Loading image...", max_entries=300)
def fetch_jpeg(url):
    r = requests.get(url, timeout=30, headers={'User-Agent': 'galaxy-bar-classifier'})
    r.raise_for_status()
    return r.content

def fetch_and_process(url, stretch):
    img = Image.open(BytesIO(fetch_jpeg(url))).convert('L')
    arr = np.array(img).astype(float)
    if stretch == 'log':
        arr = np.log1p(arr)
    elif stretch == 'asinh':
        arr = np.arcsinh(arr)
    arr = exposure.rescale_intensity(arr, out_range=(0, 255)).astype(np.uint8)
    return arr

if 'df' in st.session_state:
    df = prepare(st.session_state.df)
    st.session_state.df = df
    total = len(df)

    nav1, nav2, nav3 = st.columns([1, 2, 1])
    with nav1:
        if st.button("Previous Galaxy") and st.session_state.idx > 0:
            st.session_state.idx -= 1
    with nav2:
        n_done = int(df['classification'].isin(["barred", "unbarred", "Not Sure"]).sum())
        st.markdown(f"### Galaxy {st.session_state.idx+1} of {total}  ({n_done} classified)")
    with nav3:
        if st.button("Next Galaxy") and st.session_state.idx < total - 1:
            st.session_state.idx += 1

    row = df.iloc[st.session_state.idx]
    ra, dec = row['RAJ2000'], row['DEJ2000']
    urls = {name: f"{cutout_base}?ra={ra}&dec={dec}&layer={layer}&zoom={zoom}&size={size}"
            for name, layer in layers.items()}

    cols = st.columns(3)
    for col_box, (name, url) in zip(cols, urls.items()):
        with col_box:
            st.markdown(f"**{name}**")
            try:
                arr = fetch_and_process(url, stretch_type)
                fig, ax = plt.subplots(figsize=(3, 3))
                cmap = 'seismic' if name == 'Residual' else cmap_choice
                # FIX 3: JPEG rows run from the top, so origin='upper' keeps north up and east left
                # (origin='lower' showed every image flipped top to bottom).
                ax.imshow(arr, origin='upper', cmap=cmap)
                ax.axis('off')
                buf = BytesIO()
                fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
                plt.close(fig)
                # FIX 4: use_column_width no longer has any effect in current Streamlit
                st.image(buf.getvalue(), width="stretch")

                if show_crop:
                    h, w = arr.shape
                    crop = arr[h//4:3*h//4, w//4:3*w//4]
                    fig2, ax2 = plt.subplots(figsize=(3, 3))
                    ax2.imshow(crop, origin='upper', cmap=cmap)
                    ax2.axis('off')
                    buf2 = BytesIO()
                    fig2.savefig(buf2, format='png', bbox_inches='tight', pad_inches=0)
                    plt.close(fig2)
                    st.image(buf2.getvalue(), caption='Center Zoom', width="stretch")

            except Exception as e:
                st.error(f"Error loading {name}: {e}")

    # FIX 5: no option is pre-selected for a galaxy that has not been classified yet, and nothing is written
    # until you choose one. Before, every galaxy you opened was saved as "barred" (the first option), even
    # if you clicked "Next Galaxy" without classifying it.
    options = ["barred", "unbarred", "Not Sure"]
    current = df.at[st.session_state.idx, 'classification']
    label = st.radio(
        f"Classify galaxy {row.get('Name_x','')} (RA={ra}, Dec={dec}):",
        options=options,
        index=options.index(current) if current in options else None,
        key=f"class_{st.session_state.idx}"
    )

    df.at[st.session_state.idx, 'image_url'] = urls['Data']
    df.at[st.session_state.idx, 'model_url'] = urls['Model']
    df.at[st.session_state.idx, 'residual_url'] = urls['Residual']
    if label is not None:
        df.at[st.session_state.idx, 'classification'] = label

    df.to_csv("autosave_classified.csv", index=False)

    st.markdown("---")
    st.markdown("💾 **Download your current classification data** (the app keeps your work only while this page is open)")
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Classified CSV",
        data=csv,
        file_name="galaxies_classified.csv",
        mime='text/csv'
    )

else:
    st.info("Please upload a CSV file to begin classification. To continue earlier work, upload the CSV you downloaded.")
