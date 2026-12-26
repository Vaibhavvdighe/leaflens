# LeafLens | AI-Powered Plant Disease Detection

An agricultural computer-vision capstone and research project. The objective is to make image-based crop-condition recognition accessible through a simple web application: users provide a leaf image, the classifier analyzes it, and the interface returns the predicted crop and condition.

## My contribution

Vaibhav Vikas Dighe was an equal contributor to the undergraduate capstone, proposed the project, co-developed the end-to-end application, owned the user-facing interface, and contributed to model development and application implementation. The research and trained model were team efforts; this personal portfolio edition uses a separately prepared interface and documentation and preserves the original team's contribution.

- Team project: more than 80,000 leaf images, 38 classes across 14 crops.
- Academic evaluation: approximately 97% validation classification accuracy was recorded in the team's saved notebook. This is an academic result, not an independent rerun, field-validation result or guarantee about any individual uploaded image.
- Technologies: Python, TensorFlow/Keras, Streamlit, NumPy and Pillow.

## Demo

[Open the live LeafLens demo](https://aileaflens.streamlit.app/). No sign-in is required. Choose any of the three built-in samples for live inference, or upload a non-sensitive leaf image. On 26 December 2026, all three built-in samples matched their reference labels; signed-out access and inference were verified. This is a limited smoke test, not an independent accuracy benchmark. The original model and class mapping remain unchanged; applicable team attribution and redistribution permissions must be respected.

## Application features

- Guided three-step workflow, responsive two-panel workspace, compact result cards, and native accessible upload, replacement, reset, fullscreen preview and searchable crop selector.
- Three one-click PlantVillage examples performing actual model inference, with image provenance and attribution. They may overlap training data and do not validate field performance; see `samples/ATTRIBUTION.md`.
- Optional known-crop selection prioritizes the leading candidate for that crop without changing model scores. The overall prediction and any mismatch are preserved; the result is explicitly inconclusive when crops disagree.
- Real loading stages, skeleton-to-result transition, indeterminate button progress, subtle magnetic primary-button label, animated menus/results and reduced-motion alternatives. Native search and menu behavior are preserved rather than replaced.
- Measured inference latency (preprocessing and prediction only), sample-label comparison, model facts, and a downloadable plain-text report that retains source label, overall ranking, selected-crop ranking, and warnings. No uploaded image is embedded in the report.

## Model checks

The original model remains unchanged. A limited 28-image smoke check matched top-1 labels on 18/18 controlled PlantVillage examples and 1/10 web-sourced PlantDoc examples (top-three: 18/18 and 2/10, respectively). These are small non-random sets, not an independent accuracy benchmark, and the controlled examples may overlap training data. The results show substantial generalization risk. Do not represent the prototype as a reliable field diagnostic. See `QA_NOTES.md` and `evaluate_smoke.py` for details.

## Install and run

Use Python 3.11 and a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment before installing (Windows: `.venv\Scripts\activate`; macOS/Linux: `source .venv/bin/activate`). Then run:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

On Vaibhav's current Windows machine, double-click `Preview-Plant-Disease.cmd` to launch the existing Anaconda environment. The app reports missing model metadata or weights if they are not installed. Run `python -m unittest discover -s . -p "test_*.py"` from this folder for validation and the real model workflow test (when the weights are available).

### Model artifacts required

1. Place the team's original trained model at `model/classifier.keras` (retaining the team's attribution and any applicable redistribution permissions).
2. The included `model_config.json` records the 38 class labels in the exact order used by the original deployed classifier, 128×128 RGB input, unscaled pixel intensities, nearest-neighbor inference resizing, and softmax output. The training notebook used bilinear resizing; the personal inference interface follows the original deployed recognition code. Do not alphabetize or guess the order whenever changing models.
3. Start the app, check a healthy leaf and a known disease example from supported classes, and test invalid input. The original local model has passed its size and Git blob verification; run `python verify_model.py` before using a fresh copy. Performance and field-image compatibility must still be assessed before publishing.

## Research

- [Plant Disease Detection and Classification System: Recent Studies and Beyond](https://www.ijert.org/research/plant-disease-detection-and-classification-system-IJERTV13IS050170.pdf)
- [Advances in Plant Disease Detection and Classification Systems](https://doi.org/10.1002/9781394287260.ch7)

## Limitations and attribution

The classifier chooses among its trained classes; it cannot establish that an unfamiliar image belongs to any particular disease. This educational research prototype is not a substitute for expert agronomic assessment or treatment recommendations. Only use non-sensitive images. The capstone's [original team implementation](https://github.com/karanbir-pelia/agrodoc) documents the trained model and inference class mapping used here. This personal interface excludes the teammate's personal biography, images and resume. The team deserves attribution for its original work, and applicable permissions for redistribution must be respected.
