# Exploring Reliability and Interpretability in Black Hole Image Reconstruction from Sparse Interferometric Data

Final year BSc (Hons) Computer Science project by Shamima Ahmed.

## Project Overview

This project is an interactive reconstruction simulation that explores how black hole-like images can be reconstructed from sparse Fourier-domain telescope measurements. The system focuses on reliability and interpretability rather than image generation alone. Users can adjust observational and algorithmic settings, then inspect how those settings affect the reconstructed image and its reliability outputs.

The project was inspired by Event Horizon Telescope imaging, sparse interferometric reconstruction, PRIMO-style Fourier correlation ideas and reliability assessment methods from tomography.

## Research Question

How can uncertainty and reliability be visualised within sparse black hole computational image reconstruction systems?

## Main Features

- Synthetic black hole-like ground truth image generation
- Sparse u-v telescope sampling simulation
- Fourier-domain reconstruction
- Filtered reconstruction with smoothing and sharpening
- Iterative reconstruction with data-consistency updates
- Noise injection for simulated observational uncertainty
- PRIMO-inspired u-v correlation overlay
- Gap constraint map showing measured, inferred and weakly constrained Fourier regions
- Error map and mean squared error calculation
- Misleading reconstruction artefact detection
- Ensemble mean reconstruction
- Reconstruction stability map
- Confidence/reliability score combining error, ensemble uncertainty and u-v coverage
- Streamlit interface with grouped controls and guided explanation panels

## Project Structure

```text
.
├── app.py
├── blackhole.py
├── sampling.py
├── noise.py
├── reconstruction/
│   └── fourier.py
├── utils/
│   └── metrics.py
├── figs/
│   ├── softwaredevelopment/
│   ├── evaluation/
│   └── appendix/
├── requirements.txt
└── README.md
```

## File Responsibilities

- `app.py`  
  Main Streamlit application. Handles the interface, user controls, tabs, visualisations and overall pipeline flow.

- `blackhole.py`  
  Generates the synthetic black hole-like ground truth image using a ring, central shadow and adjustable brightness asymmetry.

- `sampling.py`  
  Creates sparse u-v sampling masks, applies Fourier-domain sampling, generates PRIMO-inspired u-v correlation overlays and classifies Fourier regions.

- `noise.py`  
  Adds simplified complex Gaussian noise to the sampled Fourier-domain measurements.

- `reconstruction/fourier.py`  
  Contains the Fourier, filtered and iterative reconstruction methods.

- `utils/metrics.py`  
  Calculates reconstruction error, MSE, misleading regions and the confidence/reliability score.

## Installation

Create and activate a Python environment, then install the required packages.

```bash
pip install -r requirements.txt
```

If `requirements.txt` is not included, install the main dependencies manually:

```bash
pip install streamlit numpy scipy matplotlib
```

## Running the Application

From the project folder, run:

```bash
streamlit run app.py
```

The app will open in a local browser window.

## AI Assistance Statement

AI tools, including OpenAI ChatGPT and Google Gemini, were used as learning and support tools during the project. They supported brainstorming, explanation of mathematical concepts, discussion of software design choices, debugging conversations and writing refinement. The final code, implementation decisions, testing, project direction and submitted report were written, adapted and reviewed by me.

## Repository

GitHub repository: (https://git.arts.ac.uk/23046580/FinalProjectShamima.git)
