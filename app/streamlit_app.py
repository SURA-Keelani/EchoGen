"""EchoGen Streamlit interface: WAV exploration and tabular model inference."""

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Resolve imports even when launched via streamlit run app/streamlit_app.py.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FEATURE_NAMES, MODEL_PATH, SCALER_PATH
from src.feature_extraction import describe_audio, extract_legacy_features, load_wav
from src.predict import load_artifacts, predict_features, prepare_features


MAX_AUDIO_BYTES = 20 * 1024 * 1024
MAX_AUDIO_SECONDS = 120
MAX_CSV_BYTES = 5 * 1024 * 1024
MAX_CSV_ROWS = 5000


def audio_lab():
    st.subheader("Audio lab")
    st.caption("Explore the waveform and acoustic descriptors of a WAV recording.")
    uploaded = st.file_uploader(
        "Upload a WAV recording", type=["wav"], key="wav_input"
    )
    if uploaded is None:
        return
    if uploaded.size > MAX_AUDIO_BYTES:
        st.error("Choose a WAV file smaller than 20 MB.")
        return

    raw = uploaded.getvalue()
    try:
        audio = load_wav(io.BytesIO(raw))
        stats = describe_audio(audio)
        if stats["duration_seconds"] > MAX_AUDIO_SECONDS:
            st.error("Choose a recording no longer than 120 seconds.")
            return
    except (ValueError, OSError) as exc:
        st.error(f"Unable to read WAV: {exc}")
        return

    a, b, c = st.columns(3)
    a.metric("Duration", f"{stats['duration_seconds']:.2f} s")
    b.metric("Sample rate", f"{stats['sample_rate_hz']:,} Hz")
    c.metric("Source channels", stats["source_channels"])

    st.audio(raw, format="audio/wav")
    # Keep charts responsive for long recordings. Use min/max envelopes to
    # preserve transients instead of plotting every audio sample.
    samples = audio.samples
    stride = max(1, int(np.ceil(len(samples) / 2400)))
    starts = np.arange(0, len(samples), stride)
    waveform = pd.DataFrame(
        {
            "Maximum": np.maximum.reduceat(samples, starts),
            "Minimum": np.minimum.reduceat(samples, starts),
        },
        index=pd.Index(starts / audio.sample_rate, name="Time (s)"),
    )
    st.subheader("Waveform")
    st.line_chart(waveform, color=["#A78BFA", "#22D3EE"])

    a, b = st.columns(2)
    a.metric("Peak amplitude", f"{stats['peak_amplitude']:.4f}")
    b.metric("RMS amplitude", f"{stats['rms_amplitude']:.4f}")

    if st.button("Extract audio descriptors", type="primary", key="extract"):
        try:
            features = extract_legacy_features(audio)
            st.dataframe(
                features.T.rename(columns={0: "Value"}),
                use_container_width=True,
            )
        except ImportError:
            st.error("Librosa is not installed. Install the project dependencies.")
        except (ValueError, OSError) as exc:
            st.error(f"Feature extraction failed: {exc}")

    st.caption(
        "Audio descriptors are for signal analysis only. They are not the "
        "voice.csv features required by the tabular model. "
        "No classifier is applied to uploaded recordings."
    )


def tabular_lab():
    st.subheader("Tabular model")
    st.caption(
        "Evaluate precomputed acoustic features using the newly trained "
        "EchoGen DNN and its saved scaler."
    )

    ready = MODEL_PATH.is_file() and SCALER_PATH.is_file()
    if not ready:
        st.info("Train the tabular model first: python -m src.train")

    with st.expander("Required CSV columns and format"):
        st.write(
            "Provide the original dataset feature definitions and units. "
            "An optional label column is ignored."
        )
        st.code(", ".join(FEATURE_NAMES), language="text")

    uploaded = st.file_uploader(
        "Upload a feature CSV", type=["csv"], key="csv_input"
    )
    if uploaded is None:
        return
    if uploaded.size > MAX_CSV_BYTES:
        st.error("Choose a CSV file smaller than 5 MB.")
        return

    try:
        data = pd.read_csv(io.BytesIO(uploaded.getvalue()), nrows=MAX_CSV_ROWS + 1)
        if len(data) > MAX_CSV_ROWS:
            raise ValueError(f"Upload no more than {MAX_CSV_ROWS:,} rows.")
        features = prepare_features(data)
    except (ValueError, OSError) as exc:
        st.error(f"Invalid feature CSV: {exc}")
        return

    st.metric("Validated samples", len(features))
    st.dataframe(features.head(10), use_container_width=True)
    if not st.button("Run tabular prediction", type="primary",
                     disabled=not ready, key="predict"):
        return

    try:
        model, scaler = load_artifacts()
        outputs = predict_features(model, scaler, features)
    except ImportError:
        st.error("TensorFlow is not installed. Install the project dependencies.")
        return
    except (ValueError, OSError) as exc:
        st.error(f"Prediction failed: {exc}")
        return

    if outputs["outside_training_range"].any():
        st.warning("Some features are outside the training range; review those rows.")
    st.dataframe(outputs, use_container_width=True)
    st.caption(
        "Predicted labels refer to the original dataset classes, not a person's "
        "gender identity. Scores are uncalibrated sigmoid outputs."
    )
    st.download_button(
        "Export results CSV",
        data=outputs.to_csv(index=False).encode("utf-8"),
        file_name="echogen_predictions.csv", mime="text/csv",
    )


def main():
    st.set_page_config(
        page_title="EchoGen | Voice Intelligence", page_icon="🎙️", layout="wide"
    )
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(ellipse at 10% 0%, #24143f 0%, transparent 40%),
                        radial-gradient(ellipse at 95% 12%, #0c3040 0%, transparent 35%),
                        #080c16;
        }
        .block-container {max-width: 1080px; padding-top: 3rem;}
        .echo-title {
            font-size: clamp(2.5rem, 6vw, 4rem); font-weight: 800;
            letter-spacing: -0.06em;
            background: linear-gradient(100deg, #c4b5fd, #67e8f9);
            -webkit-background-clip: text; background-clip: text; color: transparent;
        }
        [data-testid="stMetric"] {
            padding: .8rem 1rem; border: 1px solid #30334d;
            border-radius: 14px; background: #111827;
        }
        </style>
        <div class="echo-title">EchoGen</div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Voice signal analysis · Deep learning research")
    audio_tab, model_tab = st.tabs(["Audio lab", "Tabular model"])
    with audio_tab:
        audio_lab()
    with model_tab:
        tabular_lab()


if __name__ == "__main__":
    main()
