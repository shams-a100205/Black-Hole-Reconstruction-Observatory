# AI Assistance Statement:
# I used OpenAI ChatGPT and Google Gemini as learning and support tools during this project.
# AI tools helped explain mathematical concepts, discuss possible feature design,
# review debugging issues and improve written explanations.
# The final code in this file was written, tested and adapted by me.

import streamlit as st
import matplotlib.pyplot as plt
import numpy as np

from blackhole import generate_black_hole
from sampling import (
    radial_mask,
    apply_sampling,
    uv_correlation_overlay,
    classify_uv_regions,
    uv_constraint_score,
)
from noise import add_noise
from reconstruction.fourier import (
    reconstruct_fourier,
    reconstruct_filtered,
    reconstruct_iterative,
)
from utils.metrics import (
    compute_error,
    mse,
    misleading_regions,
    reliability_score,
)

#####################
###PAGE CONFIG
#####################

st.set_page_config(
    page_title="‧₊˚✩ 🪐✩˚₊‧Black Hole Reconstruction Observatory‧₊˚✩ 🪐₊‧",
    layout="wide",
    initial_sidebar_state="expanded"
)

### CSS #####################


st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Inter:wght@400;500;600;700&display=swap');

/* Dark space background with smaller random-looking stars */
.stApp {
    background:
        radial-gradient(circle at 7% 12%, rgba(255,255,255,0.9) 0 1px, transparent 1.5px),
        radial-gradient(circle at 19% 48%, rgba(255,255,255,0.55) 0 0.8px, transparent 1.4px),
        radial-gradient(circle at 31% 76%, rgba(255,255,255,0.75) 0 1px, transparent 1.5px),
        radial-gradient(circle at 93% 11%, rgba(255,255,255,0.45) 0 0.7px, transparent 1.3px),
        radial-gradient(circle at 38% 47%, rgba(255,255,255,0.65) 0 0.9px, transparent 1.4px),
        radial-gradient(circle at 43% 84%, rgba(255,255,255,0.75) 0 0.8px, transparent 1.4px),
        radial-gradient(circle at 89% 82%, rgba(255,255,255,0.55) 0 0.7px, transparent 1.3px),
        radial-gradient(circle at 11% 22%, rgba(255,255,255,0.7) 0 0.8px, transparent 1.4px),
        radial-gradient(circle at 27% 64%, rgba(255,255,255,0.5) 0 0.7px, transparent 1.3px),
        radial-gradient(circle at 41% 11%, rgba(255,255,255,0.8) 0 1px, transparent 1.5px),
        radial-gradient(circle at 43% 21%, rgba(255,255,255,0.45) 0 0.7px, transparent 1.3px),
        radial-gradient(circle at 58% 67%, rgba(255,255,255,0.65) 0 0.9px, transparent 1.4px),
        radial-gradient(circle at 2% 22%, rgba(255,255,255,0.9) 0 1px, transparent 1.5px),
        radial-gradient(circle at 37% 38%, rgba(255,255,255,0.55) 0 0.8px, transparent 1.4px),
        radial-gradient(circle at 5% 67%, rgba(255,255,255,0.75) 0 1px, transparent 1.5px),
        radial-gradient(circle at 28% 26%, rgba(255,255,255,0.45) 0 0.7px, transparent 1.3px),
        radial-gradient(circle at 92% 92%, rgba(255,255,255,0.65) 0 0.9px, transparent 1.4px),
        radial-gradient(circle at 26% 35%, rgba(255,255,255,0.75) 0 0.8px, transparent 1.4px),
        radial-gradient(circle at 73% 34%, rgba(255,255,255,0.75) 0 0.8px, transparent 1.4px),
        radial-gradient(circle at 66% 73%, rgba(255,255,255,0.6) 0 0.9px, transparent 1.4px),
        radial-gradient(circle at 82% 28%, rgba(255,255,255,0.9) 0 1px, transparent 1.6px),
        radial-gradient(circle at 20% 20%, rgba(255, 120, 0, 0.08), transparent 22%),
        linear-gradient(to bottom, #02040a, #050b1f 45%, #020617);
    background-size:
        311px 241px,
        421px 337px,
        383px 293px,
        467px 359px,
        541px 431px,
        613px 487px,
        719px 521px,
        auto,
        auto;
    color: #f8fafc;
    font-family: 'Inter', sans-serif;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(to bottom, rgba(2, 6, 23, 0.98), rgba(15, 23, 42, 0.98));
    border-right: 1px solid rgba(255, 160, 60, 0.14);
    box-shadow: 8px 0 30px rgba(0, 0, 0, 0.35);
}

/* NASA-inspired title style */
h1 {
    font-family: 'Orbitron', sans-serif !important;
    font-weight: 900 !important;
    letter-spacing: 1.2px !important;
    text-shadow:
        0 0 8px rgba(255, 140, 0, 0.35),
        0 0 18px rgba(255, 110, 0, 0.18);
}

/* Section headings */
h2, h3 {
    font-family: 'Orbitron', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: 0.5px;
}

/* Main container */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Image / chart styling: black border only */
canvas, img {
    border-radius: 18px !important;
    border: 3px solid #000000 !important;
    box-shadow:
        0 0 18px rgba(255, 116, 0, 0.16),
        0 0 34px rgba(255, 140, 0, 0.07) !important;
}

/* Remove white plot/card border effect */
div[data-testid="stImage"],
div[data-testid="stPyplot"] {
    border: none !important;
    background: transparent !important;
    padding: 0 !important;
    box-shadow: none !important;
}

/* Metric cards */
div[data-testid="metric-container"] {
    background: rgba(255,255,255,0.035);
    border: 1px solid rgba(255, 170, 80, 0.18);
    padding: 14px;
    border-radius: 18px;
    box-shadow: 0 0 14px rgba(255, 145, 0, 0.06);
}

/* Remove orange block around sliders */
.stSlider [data-baseweb="slider"] {
    background: transparent !important;
}

.stSlider [data-baseweb="slider"] > div {
    background: transparent !important;
}

/* Slider labels */
.stSlider label {
    color: #fed7aa !important;
    font-weight: 600;
}

/* Slider track */
.stSlider [data-baseweb="slider"] div[role="presentation"] {
    background-color: rgba(255,255,255,0.18) !important;
}

/* Slider thumb */
.stSlider [role="slider"] {
    background-color: #ff9f1c !important;
    border: 2px solid #000000 !important;
    box-shadow: 0 0 10px rgba(255, 159, 28, 0.65);
}

/* Expanders */
.streamlit-expanderHeader {
    font-family: 'Inter', sans-serif !important;
    color: #f8fafc !important;
    background: rgba(255,255,255,0.03);
    border-radius: 12px;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-family: 'Orbitron', sans-serif;
    color: #fed7aa;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #ffffff;
    border-bottom: 2px solid #ff9f1c;
}

/* Captions */
.stCaption, caption, small {
    color: #cbd5e1 !important;
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 16px;
    border: 1px solid rgba(255, 160, 60, 0.18);
    box-shadow: 0 0 16px rgba(255, 140, 0, 0.06);
}

/* Purple → orange ombre titles */

h1{
            
    font-family: 'Orbitron', sans-serif !important;
    font-weight: 900 !important;
    letter-spacing: 1.2px !important;
            
    background: linear-gradient(
        90deg,
        #6d28d9 0%,
        #9333ea 25%,
        #c084fc 45%,
        #f26716 75%,
        #ffb347 100%
    );

    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;

    display: inline-block;

}
            
/* Centre align tabs */
button[data-baseweb="tab"] {
    display: flex;
    justify-content: center;
    align-items: center;
    text-align: center;
    flex-grow: 1;
}

/* Centre the entire tab list */
div[data-baseweb="tab-list"] {
    justify-content: center;
    gap: 1.5rem;
}
        
h2 {
    font-family: 'Orbitron', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: 0.5px;

    background: linear-gradient(
        90deg,
        #fa772a 0%,
        #ffbb00 18%,
        #ff7b00 38%,
        #ffae00 68%,
        #ffe066 100%
    );

    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;

    display: inline-block;

    filter:
        drop-shadow(0 0 5px rgba(255, 60, 0, 0.30))
        drop-shadow(0 0 12px rgba(255, 140, 0, 0.20));
}
    
h3 {
    font-family: 'Orbitron', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: 0.5px;

    color: #d12b02 !important;

    filter:
        drop-shadow(0 0 5px rgba(255, 60, 0, 0.30))
        drop-shadow(0 0 12px rgba(255, 140, 0, 0.20));
}
            
.center-heading {
    width: 100%;
    text-align: center;
    margin-bottom: 1rem;
}

.center-heading h2 {
    display: inline-block;
}

</style>
""", unsafe_allow_html=True)

######################
#HEADER
######################
st.markdown("""
<h1 style='font-size: 3.9rem; text-align: center; margin-bottom: 0;'>
Black Hole Reconstruction Observatory ‧₊˚ 🪐‧
</h1>

<h5 style='text-align: center; margin-top: 0.2rem;'>
Interpretable reconstruction of black hole images from sparse interferometric data
</h5>
""", unsafe_allow_html=True)

######################
# SIDEBAR
######################
st.sidebar.header("  Observatory Controls 🔭")

with st.sidebar.expander("Observation Parameters", expanded=True):
    num_telescopes = st.slider("Number of Telescopes", 5, 60, 20)
    noise_level = st.slider("Noise Level", 0.0, 1.0, 0.1)

with st.sidebar.expander("Black Hole Model", expanded=True):
    asymmetry = st.slider("Relativistic Beaming", 0.0, 1.0, 0.3)

with st.sidebar.expander("Sampling Model", expanded=True):
    rotation = st.slider("Earth Rotation (Sampling Shift)", 0.0, 3.14, 0.0)
    correlation_radius = st.slider("u-v Correlation Radius", 1, 12, 3)

with st.sidebar.expander("Reconstruction Settings", expanded=True):
    algorithm = st.selectbox(
        "Reconstruction Algorithm",
        ["Fourier", "Filtered", "Iterative"]
    )
    smoothness = st.slider("Regularisation", 0.1, 5.0, 1.0)
    iterations = st.slider("Iterations", 1, 50, 10)

with st.sidebar.expander("Reliability Analysis", expanded=True):
    ensemble_runs = st.slider("Ensemble Runs", 1, 20, 5)

with st.sidebar.expander("Visualisation", expanded=False):
    show_ground_truth = st.checkbox("Show Ground Truth", True)
    show_error = st.checkbox("Show Error Map", True)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Exploring uncertainty, reliability and interpretability in black hole image reconstruction."
)

######################
# HELPER FUNCTION
######################
def reconstruct_from_algorithm(selected_algorithm, fft_data):
    if selected_algorithm == "Fourier":
        return reconstruct_fourier(fft_data)

    if selected_algorithm == "Filtered":
        return reconstruct_filtered(fft_data, smoothness)

    return reconstruct_iterative(fft_data, mask, iterations)


def compact_image(
    title,
    image,
    cmap="afmhot",
    size=(3.2, 3.2),
    caption=None,
    border_colour="#000000"
):
    st.markdown(f"### {title}")
    if caption:
        st.caption(caption)

    fig, ax = plt.subplots(figsize=size)

    # controls the visible frame around matplotlib images
    fig.patch.set_facecolor(border_colour)
    ax.set_facecolor(border_colour)

    ax.imshow(image, cmap=cmap)
    ax.axis("off")

    plt.tight_layout(pad=0.25)
    st.pyplot(fig, use_container_width=False)


def compact_plot(title, values, caption=None):
    st.markdown(f"### {title}")
    if caption:
        st.caption(caption)

    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    ax.plot(values)
    ax.set_xlabel("Spatial Frequency", fontsize=8)
    ax.set_ylabel("Amplitude", fontsize=8)
    ax.set_title("Radial Fourier Profile", fontsize=9)
    ax.tick_params(axis="both", labelsize=7)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=False)


def guided_explanation(title, text):
    with st.expander(f"Explanation: {title}"):
        st.write(text)

def centered_header(text):
    st.markdown(
        f"<div class='center-heading'><h2>{text}</h2></div>",
        unsafe_allow_html=True
    )


######################
# PIPELINE
######################
ground_truth = generate_black_hole(asymmetry=asymmetry)

mask = radial_mask(ground_truth.shape, num_telescopes, rotation)

correlation_overlay = uv_correlation_overlay(mask, correlation_radius)
uv_regions = classify_uv_regions(mask, correlation_overlay)
uv_score = uv_constraint_score(mask, correlation_overlay)

sampled_fft = apply_sampling(ground_truth, mask)
noisy_fft = add_noise(sampled_fft, noise_level)

reconstructed = reconstruct_from_algorithm(algorithm, noisy_fft)

error_map = compute_error(reconstructed, ground_truth)
misleading = misleading_regions(reconstructed, error_map)
error_value = mse(reconstructed, ground_truth)

######################
# ENSEMBLE UNCERTAINTY
######################
ensemble = []

for _ in range(ensemble_runs):
    noisy_sample = add_noise(sampled_fft, noise_level)
    ensemble_img = reconstruct_from_algorithm(algorithm, noisy_sample)
    ensemble.append(ensemble_img)

ensemble = np.array(ensemble)

mean_recon = np.mean(ensemble, axis=0)
std_map = np.std(ensemble, axis=0)

mean_error = mse(mean_recon, ground_truth)
uncertainty = np.mean(std_map)
confidence = reliability_score(mean_error, uncertainty, uv_score) 

######################
# VISIBILITY AMPLITUDE PROFILE
######################
fft_shifted = np.fft.fftshift(noisy_fft)
magnitude = np.abs(fft_shifted)

center = magnitude.shape[0] // 2
y, x = np.indices(magnitude.shape)
r = np.sqrt((x - center) ** 2 + (y - center) ** 2).astype(int)

tbin = np.bincount(r.ravel(), magnitude.ravel())
nr = np.bincount(r.ravel())
radial_profile = tbin / np.maximum(nr, 1)

######################
# TABS
######################
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    " Mission Briefing",
    " Reconstruction",
    "Fourier & Sampling",
    "Reliability Analysis",
    " Algorithm Comparison"
])

######################
# TAB 1 — MISSION BRIEFING
######################
with tab1:
    centered_header("Mission Briefing 🚀")

    st.markdown("""
    ### Mission Supplementary Information:

    In 2019, computer scientist Katie Bouman became widely recognised for helping develop the computational imaging method - an algorithm, used to create the first-ever image of a black hole by the Event Horizon Telescope collaboration.
    """)

    col1, col2, col3 = st.columns([1,1.4,1])

    with col2:
        st.image("bouman.png", width=520)

    st.markdown(
        "<p style='text-align: center; color: #cbd5e1; font-size: 0.9rem;'>"
        "Katie Bouman presenting the first reconstructed black hole image (EHT Collaboration, 2019)"
        "</p>",
        unsafe_allow_html=True
    )

    st.markdown("""

    Because black holes absorb all light that enters them, they cannot be photographed directly like ordinary objects. 
    Instead, scientists rely on observing the glowing material surrounding them, known as an **accretion disc** which is extremely hot gas and dust orbiting at enormous speeds around the black hole.

    As this material spirals inward, friction and collisions generate huge amounts of heat and electromagnetic radiation, allowing telescopes to detect signals from the region surrounding the event horizon. This application simulates a simplified version of that imaging process.

    The famous black hole image was not captured by a single camera, it was reconstructed computationally using sparse telescope data collected across Earth through a technique called interferometry!

    This web app explores *how* black hole images are reconstructed and also a deeper question:

    ### *How reliable is a reconstructed scientific image when large amounts of information are missing?*

    This application simulates a simplified version of black hole image reconstruction.

    This app:
    - generates a synthetic black hole image
    - converts it into Fourier space
    - removes information to imitate limited telescope coverage
    - adds observational noise
    - reconstructs the image using multiple algorithms
    - analyses uncertainty, stability, and reconstruction reliability

    The project combines ideas from:
    - Event Horizon Telescope imaging
    - PRIMO-inspired Fourier correlation methods
    - reliability assessment techniques used in tomographic medical imaging

    ### Scientific Inspiration

    The project was heavily inspired by:
    - Katie Bouman’s computational imaging work for the Event Horizon Telescope
    - PRIMO black hole reconstruction research
    - Bayesian reliability assessment papers from tomographic imaging
                
    First black hole image (M87*, 2019):
    https://eventhorizontelescope.org/

    ### How to Navigate the Application

    - **Observation Result** shows the reconstructed black hole image and compares it to the original synthetic target.
    - **Fourier & Telescope Sampling** explains how telescope coverage affects the reconstruction process.
    - **Reliability Analysis** visualises uncertainty, misleading regions, reconstruction stability, and confidence.
    - **Algorithm Comparison** allows you to compare how different reconstruction methods behave under identical conditions.

    You can experiment using the Observatory Controls in the sidebar to:
    - increase or reduce telescope coverage
    - add observational noise
    - change reconstruction methods
    - modify relativistic asymmetry
    - explore uncertainty through ensemble runs

    If you'd like to learn more about the scientific foundations behind this project, read the PRIMO reconstruction paper here:

    https://arxiv.org/abs/2408.10322

    """)

    st.info(
            "Core idea: the reconstructed black hole image is not a direct photograph. "
            "It is one possible interpretation of incomplete data."
        )

    st.markdown("### Who is this for?")
    st.write("""
    - Physics, astronomy and computer science students learning about computational image reconstruction  
    - Researchers exploring reconstruction uncertainty  
    - Users with an interest in black hole imaging, Fourier sampling and scientific visualisation
    - Viewers trying to understand how black hole images are inferred  
    - Educators demonstrating how sparse data, noise and algorithm choice affect reconstructed images
    - Anyone interested in the relationship between data, algorithms and scientific trust  
    """)

######################
# TAB 2 — RECONSTRUCTION
######################
with tab2:
    centered_header("Observation Result")

    col1, col2, col3 = st.columns([1, 1, 0.8])

    with col1:
        compact_image(
            "Reconstruction",
            reconstructed,
            cmap="afmhot",
            size=(3.4, 3.4),
            caption="The image reconstructed from incomplete noisy telescope data."
        )

        guided_explanation(
            "Reconstruction",
            """
        This is the image the computer has rebuilt from incomplete telescope data.

        The important thing to remember is that this is not a normal photograph. 
        The app has removed lots of information first, then asked the reconstruction algorithm to guess what the black hole image could look like.

        If the reconstruction looks messy or incomplete, that usually means the telescope data was too sparse, too noisy, or the chosen algorithm struggled.
        """
        )
        st.metric("MSE", f"{error_value:.4f}")

        guided_explanation(
            "MSE",
            """
        MSE stands for Mean Squared Error.

        It is a number that measures how different the reconstructed image is from the ground truth image.

        A lower number usually means the reconstruction is closer to the original image.
        A higher number means the reconstruction is less accurate.
        """
        )

    with col2:
        if show_ground_truth:
            compact_image(
                "Ground Truth",
                ground_truth,
                cmap="afmhot",
                size=(3.4, 3.4),
                caption="The synthetic black hole image the system is trying to recover."
            )

            guided_explanation(
                "Ground Truth",
                """
            This is the original synthetic black hole image created by the app.

            It acts like the “answer key”. In real astronomy, scientists usually do not have this perfect truth image, but in this simulation we do so that we can measure how accurate the reconstruction is.
            """
            )

    with col3:
        st.markdown("### Current Setup")
        st.write(f"Algorithm: **{algorithm}**")
        st.write(f"Telescopes: **{num_telescopes}**")
        st.write(f"Noise: **{noise_level:.2f}**")
        st.write(f"Relativistic Beaming: **{asymmetry:.2f}**")
        st.write(f"Confidence Score: **{confidence:.2f}**")

        guided_explanation(
            "Current Setup",
            """
        This panel summarises the settings currently being used.

        Changing the sliders in the sidebar changes the telescope coverage, noise, reconstruction method, and reliability score.
        This helps you test how different conditions affect the reconstructed black hole image.
        """
        )

###########################################
# TAB 3 — FOURIER & SAMPLING
###########################################
with tab3:
    centered_header("Fourier & Telescope Sampling")

    with st.expander("What is Fourier space?"):
        st.write("""
    Fourier space is a different way of representing an image.

    Instead of describing the image as pixels, the Fourier Transform describes it using spatial frequencies. 
    Low frequencies represent large smooth structures, while high frequencies represent fine detail and sharp edges. This is important because telescopes like the Event Horizon Telescope do not capture a normal photograph of a black hole, they collect partial Fourier measurements from telescope pairs spread across Earth.

    In this application, the synthetic black hole image is converted into Fourier space using a Fast Fourier Transform (FFT). 
    Large portions of that information are then removed to imitate sparse telescope coverage, observational noise is added and the system attempts to reconstruct the image again.
    """)

    with st.expander("What role does this play in this app?"):
        st.write("""
    The telescopes in this simulation don't directly capture a complete image, they collect partial information about the image structure in Fourier space.

    Some measurements describe the overall shape of the black hole image, while others describe finer detail. Because telescope coverage is limited, large amounts of information are missing, so the reconstruction algorithm must estimate those missing regions as accurately as possible.

    This is why sparse telescope coverage can create uncertainty, artefacts, or misleading detail in the final reconstruction.
    """)

    row1a, row1b = st.columns(2)

    with row1a:
        compact_image(
            "Interferometric Telescope Coverage",
            mask,
            cmap="gray",
            caption="White areas show measured Fourier samples. Dark areas are missing data.",
            border_colour="#28143b"
        )

        guided_explanation(
            "Interferometric Telescope Coverage",
            """
        This shows which parts of Fourier space were measured by the simulated telescope array.

        White areas mean data was collected.
        Black areas mean data is missing.

        The more missing data there is, the harder it is to reconstruct the image accurately.
        """
        )

    with row1b:
        compact_image(
            "u-v Correlation Zones",
            correlation_overlay,
            cmap="Blues",
            caption="PRIMO-inspired regions that may be partly constrained by nearby measurements."
        )

        guided_explanation(
            "u-v Correlation Zones",
            """
        This shows areas near measured telescope data that may still be partly useful.

        The PRIMO paper explains that black hole images are compact, so nearby Fourier measurements are connected to each other.

        That means some missing gaps are not completely unknown and they may be partially inferred from nearby data.
        """
        )

    row2a, row2b = st.columns(2)

    with row2a:
        compact_image(
            "Gap Constraint Map",
            uv_regions,
            cmap="viridis",
            caption=f"Classifies weak gaps, inferred regions, and directly measured samples. Coverage: {uv_score:.2%}"
        )

        guided_explanation(
            "Gap Constraint Map",
            """
        This map shows how much of Fourier space is actually supported by telescope measurements.

        The bright yellow regions are areas that were directly measured by the simulated telescope network. 
        These are the most trustworthy parts because the system has real observational data there.

        The blue/green regions were not measured directly, but they are close enough to measured areas that the reconstruction algorithm can partly infer what may exist there. 
        These regions are less certain, but still guided by nearby information.

        The dark purple regions are weakly constrained gaps. 
        Very little information exists there, so the reconstruction has to rely more heavily on mathematical assumptions and estimation.

        The coverage score shows how much Fourier space is either directly measured or reasonably constrained by nearby measurements.

        For example, a coverage value of 48.79% means that around half of the Fourier information is supported either by direct telescope measurements or by nearby correlated regions, while the remaining areas are highly uncertain.

        This matters because black hole images are reconstructed from incomplete telescope data rather than normal photographs. 
        The more constrained Fourier space is, the more reliable the final reconstruction tends to be.
        """
        )

    with row2b:
        compact_plot(
            "Visibility Amplitude",
            radial_profile,
            caption="Shows Fourier component strength across spatial frequency."
        )

        guided_explanation(
            "Visibility Amplitude",
            """
        This graph shows how much information exists at different spatial frequencies in the reconstruction.

        Lower spatial frequencies represent the large-scale structure of the image, such as the overall shape of the black hole ring. 
        Higher spatial frequencies represent smaller details and sharper features.

        Peaks in the graph indicate frequencies where stronger image information is present. 
        If more information exists at higher frequencies, the reconstruction may contain sharper or more detailed structures.

        If the graph falls off quickly, it usually means the reconstruction is mainly capturing the broad shape rather than fine detail.

        This helps explain how much structural detail the telescope measurements were able to recover from incomplete Fourier data.
        """
        )

###########################################
# TAB 4 — RELIABILITY ANALYSIS
###############################################################
with tab4:
    centered_header("Reliability Analysis")

    score_col, text_col = st.columns([0.7, 1.3])

    with score_col:
        st.metric("Confidence Score", f"{confidence:.2f}")

        if confidence < 0.4:
            st.warning("Low reliability")
        elif confidence < 0.7:
            st.info("Moderate reliability")
        else:
            st.success("High reliability")

    with text_col:
        st.write(
            "This score combines reconstruction error, ensemble uncertainty, "
            "and how much Fourier space is directly measured or inferred from nearby data."
        )

        guided_explanation(
            "Confidence Score",
            """
        The confidence score is a simplified reliability estimate.

        It combines three things:
        how accurate the reconstruction is,
        how stable it is across repeated noisy runs,
        and how much telescope data was measured or partly constrained.

        A higher score means the reconstruction is more reliable.
        A lower score means the image should be treated with more caution.
        """
        )

    row1a, row1b = st.columns(2)

    with row1a:
        if show_error:
            compact_image(
                "Reconstruction Error Distribution",
                error_map,
                cmap="hot",
                caption="Brighter regions indicate larger disagreement with the ground truth."
            )
            guided_explanation(
                "Reconstruction Error Distribution",
                """
            This shows where the reconstruction differs from the ground truth.

            Brighter areas mean larger error.

            This helps reveal where the image is inaccurate, even if the reconstruction looks visually convincing.
            """
            )

    with row1b:
        compact_image(
            "Potential Reconstruction Artefacts",
            misleading,
            cmap="Reds",
            caption="Highlights visually strong regions that also have high reconstruction error."
        )

        guided_explanation(
            "Potential Reconstruction Artefacts",
            """
        Artefacts are image features that look real but may have been created by the reconstruction process.

        This panel highlights areas that look strong or detailed but also have high error.

        It helps answer the question: is this detail trustworthy, or is it a reconstruction mistake?
        """
        )

    row2a, row2b = st.columns(2)

    with row2a:
        compact_image(
            "Reconstruction Stability Map",
            std_map,
            cmap="viridis",
            caption="Variation across ensemble runs. Lower variation means higher stability."
        )

        guided_explanation(
            "Reconstruction Stability Map",
            """
        This map shows how consistent the reconstruction is across repeated runs.

        The app reconstructs the black hole image multiple times using slightly different noise each time, then measures how much each area changes between runs.

        Areas with very little change are more stable and reliable. Areas that change a lot are less stable, meaning the reconstruction is more uncertain there.

        This image often looks like coloured static because it is not showing the black hole itself. 
        It is showing variation and instability inside the reconstruction process.
        """
        )

    with row2b:
        compact_image(
            "Ensemble Mean Reconstruction",
            mean_recon,
            cmap="afmhot",
            caption="Average reconstruction across repeated noisy measurements."
        )

        guided_explanation(
            "Ensemble Mean Reconstruction",
            """
        An ensemble means a collection of multiple reconstruction runs.

        Instead of trusting a single reconstruction, the app repeats the process several times using slightly different noisy measurements.

        The ensemble mean reconstruction is the average of all those runs combined together.

        Averaging helps reduce random noise and produces a more stable estimate of what the black hole image may actually look like.

        This is useful because single reconstructions can sometimes contain random artefacts or unstable details.
        """
        )

        with st.expander("Explanation: Why Multiple Reconstructions Are Used"):
            st.write("""
        The app does not reconstruct the image just once!

        It repeats the reconstruction multiple times using slightly different random noise each time. 
        This simulates how real telescope measurements can vary between observations.

        By comparing all these runs together, the app can estimate which image features stay consistent and which are unstable.

        This helps measure reliability rather than trusting a single reconstruction blindly.
        """)

###########################################
# TAB 5 — ALGORITHM COMPARISON
###########################################
with tab5:
    centered_header("Algorithm Comparison")

    st.write(
        "This compares how different reconstruction methods behave using the same sampled telescope data."
    )
    

    colA, colB, colC = st.columns(3)

    methods = ["Fourier", "Filtered", "Iterative"]

    for col, method in zip([colA, colB, colC], methods):
        with col:
            img = reconstruct_from_algorithm(method, noisy_fft)
            err = mse(img, ground_truth)

            compact_image(
                method,
                img,
                cmap="afmhot",
                size=(2.8, 2.8),
                caption=f"Error: {err:.4f}"
            )