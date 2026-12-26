"""Portfolio demo of the original collaborative leaf classifier."""
from pathlib import Path
from time import perf_counter
import hashlib
import html
import logging

import streamlit as st

from inference import predict_scores, rank_scores, read_config, split_label
from app_support import create_report, decode_image, load_samples, score_text

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model" / "classifier.keras"
CONFIG = ROOT / "model_config.json"
AUTO = "Auto-detect crop"
LOG = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def load_classifier(path, modified_ns):
    import tensorflow as tf
    return tf.keras.models.load_model(path, compile=False, safe_mode=True)


def clear_analysis():
    for key in ("leaf_analysis", "analysis_error", "run_requested"):
        st.session_state.pop(key, None)


def choose_sample(sample_id):
    clear_analysis()
    st.session_state.sample_id = sample_id
    st.session_state.upload_epoch += 1
    st.session_state.known_crop = AUTO
    st.session_state.run_requested = True


def upload_changed():
    clear_analysis()
    st.session_state.sample_id = None


def reset_workspace():
    clear_analysis()
    st.session_state.sample_id = None
    st.session_state.upload_epoch += 1
    st.session_state.known_crop = AUTO


def request_analysis():
    st.session_state.run_requested = True
    st.session_state.pop("analysis_error", None)


def render_steps(slot, has_image, busy, done):
    labels = [("1", "Choose image", has_image), ("2", "Select crop (optional)", done or busy), ("3", "Analyze and review", done)]
    active = 2 if busy or done else (1 if has_image else 0)
    sections = []
    for idx, (number, label, complete) in enumerate(labels):
        css_class = "complete" if complete else "active" if idx == active else ""
        caption = "&#10003;" if complete else number
        aria = ' aria-current="step"' if idx == active else ""
        sections.append(f'<li class="{css_class}"{aria}><span class="step-number" aria-hidden="true">{caption}</span><span>{label}</span></li>')
    slot.markdown('<ol class="workflow" aria-label="Analysis workflow">' + ''.join(sections) + '</ol>', unsafe_allow_html=True)


def ranked_rows(items):
    entries = []
    for i, item in enumerate(items, 1):
        value = html.escape(score_text(item["score"]))
        width = min(100, max(0, item["score"] * 100))
        entries.append(f'<div class="score-row" style="--delay:{(i-1)*55}ms"><div class="score-label"><span>{html.escape(item["label"])}</span><strong>{value}</strong></div><div class="score-track" aria-hidden="true"><div style="width:{width:.3f}%"></div></div></div>')
    st.markdown('<div class="score-list">' + ''.join(entries) + '</div>', unsafe_allow_html=True)


def render_result(labels, saved, crop_hint, image_name, sample):
    result = rank_scores(labels, saved["scores"], crop_hint)
    top = result["top"]
    candidate = result["selected_top"] or top
    mode = "review" if result["mismatch"] or result["low_or_close"] else "match"
    if result["mismatch"]:
        status = "Crop mismatch - review needed"
        overline = f"Best candidate within {crop_hint}"
        detail = f"Overall model match: {top['label']} ({score_text(top['score'])}). The model disagrees with your crop selection; this result is inconclusive."
    elif result["low_or_close"]:
        status = "Uncertain match - review needed"
        overline = f"Best candidate within {crop_hint}" if crop_hint else top["crop"]
        detail = "The top score is low or another class is close. Try a clearer leaf image and review the other matches."
    else:
        status = "Top model match - unverified"
        overline = f"Best candidate within {crop_hint}" if crop_hint else top["crop"]
        detail = "This is the highest-scoring class, not a confirmed diagnosis."
    elapsed = saved.get("inference_seconds")
    timing = f'<span class="timing" title="Image preprocessing and model prediction">{elapsed:.2f} s inference</span>' if elapsed is not None else ""
    st.markdown(f'<div class="result-meta"><span role="status">Analysis complete</span>{timing}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<section class="result-card {mode}" aria-label="Model result"><div class="result-state"><span class="state-dot"></span>{html.escape(status)}</div>'
        f'<div class="result-overline">{html.escape(overline)}</div>'
        f'<div class="result-condition">{html.escape(candidate["condition"] or candidate["label"])}</div>'
        f'<div class="result-score"><strong>{html.escape(score_text(candidate["score"]))}</strong><span>Raw model score</span></div>'
        f'<div class="result-detail">{html.escape(detail)}</div></section>', unsafe_allow_html=True,
    )
    if sample:
        agreement = top["label"] == sample["label"]
        st.markdown(f'<div class="reference-label"><strong>Sample reference:</strong> {html.escape(sample["label"])}<br><span>{"Overall model matches the dataset label." if agreement else "Overall model differs from the dataset label."}</span></div>', unsafe_allow_html=True)
    if crop_hint:
        alternatives = [x for x in result["crop_matches"] if x["label"] != candidate["label"]]
        if alternatives:
            st.markdown(f"#### Other matches within {crop_hint}")
            ranked_rows(alternatives[:4])
        with st.expander("Overall model ranking", expanded=False, key="overall_ranking"):
            ranked_rows(result["ranked"][:3])
            st.caption("Original, unnormalized scores; the crop selector does not change model output.")
    else:
        st.markdown("#### Other top matches")
        ranked_rows(result["ranked"][1:3])
    st.caption("Raw scores are not calibrated probabilities. Field photos can be misclassified, even at high scores. This is a research prototype.")
    st.download_button("Download analysis report", data=create_report(result, crop_hint, elapsed or 0., image_name, sample), file_name="leaflens-analysis.txt", mime="text/plain", key="download_report", icon=":material/download:", width="stretch", on_click="ignore")


def skeleton(slot, stage):
    slot.markdown(f'<div class="result-loading" role="status" aria-live="polite"><strong>{html.escape(stage)}</strong><div aria-hidden="true" class="skeleton-block"></div><div aria-hidden="true" class="skeleton-line wide"></div><div aria-hidden="true" class="skeleton-line short"></div><div aria-hidden="true" class="skeleton-line wide"></div><div aria-hidden="true" class="skeleton-line mid"></div></div>', unsafe_allow_html=True)


def progress_button(slot, stage):
    slot.markdown(f'<div class="analyze-progress" role="status" aria-live="polite"><span class="loading-wheel" aria-hidden="true"></span>{html.escape(stage)}</div>', unsafe_allow_html=True)


st.set_page_config(page_title="LeafLens | Plant Disease Detection", layout="wide")
st.html(ROOT / "ui.css")
# The optional pointer behavior is strictly local and attaches only to the analyze label.
st.html('<script>' + (ROOT / "motion.js").read_text(encoding="utf-8") + '</script>', unsafe_allow_javascript=True)

st.markdown('<header class="app-hero"><div class="hero-mark" aria-hidden="true"></div><div class="app-heading"><h1>LeafLens</h1><p>AI-powered plant disease detection and crop-condition analysis.</p></div><a class="portfolio-link" href="https://vaibhavvdighe.github.io/" target="_blank" rel="noopener noreferrer">Portfolio &#8599;</a></header>', unsafe_allow_html=True)
if not MODEL.is_file() or not CONFIG.is_file():
    st.warning("The trained model or class metadata is missing. Predictions are unavailable.")
    st.stop()
try:
    configuration = read_config(CONFIG)
except (OSError, ValueError, KeyError, TypeError):
    st.error("The model configuration is invalid. The deployment owner needs to correct it.")
    st.stop()
labels = configuration["class_labels"]
crops = sorted({split_label(label)[0] for label in labels})
samples = load_samples(ROOT / "samples")
for key, default in (("sample_id", None), ("upload_epoch", 0), ("known_crop", AUTO)):
    if key not in st.session_state:
        st.session_state[key] = default
step_slot = st.empty()

with st.container(key="analysis_workspace"):
    input_col, result_col = st.columns([1, 1.06], gap="large")
    with input_col:
        with st.container(border=True, key="input_panel"):
            st.markdown('<div class="panel-heading"><h2>Leaf image</h2><p>Upload a single leaf or try a labeled example.</p></div>', unsafe_allow_html=True)
            if samples:
                with st.container(key="sample_picker"):
                    st.markdown('<div class="section-label">Try a sample <span>Runs live inference</span></div>', unsafe_allow_html=True)
                    sample_cols = st.columns(len(samples), gap="small")
                    for idx, item in enumerate(samples):
                        with sample_cols[idx]:
                            st.button(item["name"], key=f"sample_{item['id']}", width="stretch", on_click=choose_sample, args=(item["id"],), type="secondary")
            uploaded = st.file_uploader("Choose or replace leaf image", type=["jpg", "jpeg", "png"], key=f"leaf_upload_{st.session_state.upload_epoch}", help="Non-sensitive JPG or PNG, up to 10 MB and 25 megapixels.", on_change=upload_changed)
            crop_selection = st.selectbox("Known crop (optional)", [AUTO, *crops], help="Search for a crop if you know it. This prioritizes within-crop matches, without changing model scores.", key="known_crop", filter_mode="fuzzy")
            crop_hint = None if crop_selection == AUTO else crop_selection
            sample = next((item for item in samples if item["id"] == st.session_state.sample_id), None)
            leaf = None
            fingerprint = None
            image_name = ""
            if uploaded is not None or sample is not None:
                raw = uploaded.getvalue() if uploaded is not None else sample["raw"]
                image_name = uploaded.name if uploaded is not None else sample["file"]
                try:
                    leaf = decode_image(raw)
                    # Include model and configuration identity so stale analyses cannot be reused after replacement.
                    fingerprint = hashlib.sha256(raw + CONFIG.read_bytes() + str(MODEL.stat().st_mtime_ns).encode()).hexdigest()
                    st.image(leaf, caption=f"{leaf.width} x {leaf.height} px | {len(raw)/1024:.1f} KB", width="stretch")
                    if sample:
                        st.caption(f"[PlantVillage (Mohanty et al.) sample]({sample['source']}) · [{sample['license']}]({sample['license_url']})")
                except ValueError as exc:
                    st.error(str(exc))
            if leaf is None:
                st.markdown('<div class="image-placeholder"><strong>Image preview</strong><p>Use the uploader or run a sample to get started.</p></div>', unsafe_allow_html=True)
            saved = st.session_state.get("leaf_analysis")
            if saved and saved["fingerprint"] != fingerprint:
                st.session_state.pop("leaf_analysis", None)
            requested = st.session_state.pop("run_requested", False) and leaf is not None
            with st.container(key="analysis_actions"):
                run_col, reset_col = st.columns([2.3, 1], gap="small")
                with run_col:
                    action_slot = st.empty()
                with reset_col:
                    st.button("Reset", key="reset", icon=":material/restart_alt:", width="stretch", disabled=leaf is None and uploaded is None and sample is None and crop_hint is None, on_click=reset_workspace)
            jump_slot = st.empty()
            with st.expander("Tips for a usable image", key="input_tips"):
                st.markdown("- Frame one supported crop leaf; keep it well lit and in focus.\n- Avoid crowded backgrounds, several leaves, extreme shadows and non-leaf objects.\n- Use the native image fullscreen control to inspect the preview.\n- Uploading an image does not establish that it belongs to a trained class.")
    with result_col:
        with st.container(border=True, key="result_panel"):
            st.markdown('<div class="panel-heading"><h2>Analysis results</h2><p>Review the strongest matches and any uncertainty.</p></div>', unsafe_allow_html=True)
            result_slot = st.empty()
            if requested:
                render_steps(step_slot, True, True, False)
                progress_button(action_slot, "Preparing model...")
                skeleton(result_slot, "Preparing the classifier")
                try:
                    model = load_classifier(str(MODEL), MODEL.stat().st_mtime_ns)
                    progress_button(action_slot, "Analyzing leaf...")
                    skeleton(result_slot, "Running image inference")
                    start = perf_counter()
                    scores = predict_scores(model, leaf, configuration)
                    st.session_state.leaf_analysis = {"fingerprint": fingerprint, "scores": scores, "inference_seconds": perf_counter() - start}
                    st.session_state.pop("analysis_error", None)
                except Exception:
                    LOG.exception("Leaf inference failed")
                    st.session_state.pop("leaf_analysis", None)
                    st.session_state.analysis_error = fingerprint
            saved = st.session_state.get("leaf_analysis")
            done = bool(saved and saved["fingerprint"] == fingerprint)
            render_steps(step_slot, leaf is not None, False, done)
            if done:
                jump_slot.markdown('<a class="jump-result" href="#analysis-results">View analysis results &#8595;</a>', unsafe_allow_html=True)
            action_slot.button("Analyze leaf" if not done else "Analyze again", type="primary", width="stretch", disabled=leaf is None, key="analyze", on_click=request_analysis, icon=":material/biotech:")
            with result_slot.container():
                if done:
                    render_result(labels, saved, crop_hint, image_name, sample)
                elif fingerprint is not None and st.session_state.get("analysis_error") == fingerprint:
                    st.error("Recognition could not complete. Try again or check the deployment logs.")
                else:
                    st.markdown(f'<div class="result-empty"><div class="empty-icon" aria-hidden="true"><span></span><span></span><span></span></div><h3>{"Leaf ready to analyze" if leaf is not None else "Ready when you are"}</h3><p>{"Choose a known crop, if applicable, and select Analyze leaf." if leaf is not None else "Choose a sample to see live inference or upload your own leaf."}</p></div>', unsafe_allow_html=True)
                    st.caption("The classifier compares trained crop-condition classes; complex field photographs may be misclassified.")

with st.container(key="reference_panel"):
    with st.expander("Model and supported conditions", key="model_info"):
        st.markdown(f'<dl class="model-facts"><div><dt>Supported crops</dt><dd>{len(crops)}</dd></div><div><dt>Model classes</dt><dd>{len(labels)}</dd></div><div><dt>Input resolution</dt><dd>{configuration["image_width"]} x {configuration["image_height"]}</dd></div></dl>', unsafe_allow_html=True)
        st.markdown("**Architecture:** sequential convolutional neural network (five convolution/pooling blocks, dense classifier, softmax; 7.84 million parameters).\n\n**Stack:** Python, TensorFlow/Keras, Streamlit, NumPy and Pillow.\n\n**Scope:** image-based classification across the original trained classes; not validated for field diagnosis. Sample images may overlap the original training dataset.")
        st.markdown("**Limited model smoke check:** 18/18 controlled PlantVillage examples and 1/10 web-sourced PlantDoc examples matched their dataset labels as top predictions. These small, non-random sets do not measure independent or representative accuracy; the field-photo result indicates substantial generalization risk. [PlantDoc source](https://github.com/pratikkayal/PlantDoc-Dataset).")
        for crop in crops:
            st.markdown(f"**{crop}:** {', '.join(split_label(label)[1] or label for label in labels if split_label(label)[0] == crop)}")
        st.markdown("[Sample dataset and license](https://huggingface.co/datasets/mohanty/PlantVillage) · [Original team implementation](https://github.com/karanbir-pelia/agrodoc)")
    st.markdown('<footer class="app-footer"><div><strong>Research prototype.</strong> Collaborative undergraduate capstone.</div><nav aria-label="Project links"><a href="https://www.ijert.org/research/plant-disease-detection-and-classification-system-IJERTV13IS050170.pdf" target="_blank" rel="noopener noreferrer">Research paper &#8599;</a><a href="https://doi.org/10.1002/9781394287260.ch7" target="_blank" rel="noopener noreferrer">Wiley chapter &#8599;</a><a href="https://github.com/Vaibhavvdighe" target="_blank" rel="noopener noreferrer">GitHub profile &#8599;</a></nav></footer>', unsafe_allow_html=True)
