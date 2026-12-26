# Deploy LeafLens

This is a personal portfolio edition of the collaborative undergraduate capstone, with a new interface and README. The model configuration is grounded in the original team's training notebook and inference implementation. No personal profile assets were copied, and the original app remains unchanged. The portfolio retains its currently verified link until a replacement can be verified.

## Required input from Vaibhav

- The original trained model: [download the model file](https://github.com/karanbir-pelia/agrodoc/blob/main/model/plant_disease_detection_and_classification.keras) (94,194,956 bytes in the original team repository). Save it as `model/classifier.keras` within this folder. Run `python verify_model.py` to confirm the size and original Git blob SHA. Only publish shared weights if you have the right to redistribute them. The mapping and original inference settings are already in `model_config.json`, but we must validate the weights, actual output and runtime before publishing.
- Confirm which collaborating developers should be credited by name. Do not replace collaborative attribution with sole-authorship claims.
- Repository verified empty and public: https://github.com/Vaibhavvdighe/leaflens (main). Confirm redistribution and collaboration attribution before staging or publishing the shared model.

## Publish, then deploy

1. Save the original trained model into `model/classifier.keras` in this project folder. Verify it locally with `python verify_model.py` (the script only uses the Python standard library).
2. Test inference before publishing. Open Anaconda Prompt, change to this folder and use `conda create -n plant-disease-detection python=3.11 -y`, then `conda activate plant-disease-detection`, `python -m pip install -r requirements.txt`, and `python -m streamlit run app.py`. If the environment already exists, activate it rather than creating it again. Open the local URL shown in the console and test a healthy and diseased image. Stop the server with Ctrl+C when done.
3. The verified empty repository is `Vaibhavvdighe/leaflens`. In PowerShell, run the following from the application folder, **only once publication and redistribution permission are confirmed**. Initialize this folder as its own repository (not the parent portfolio). Stop if `git rev-parse --show-toplevel` shows the parent Portfolio path after initialization.

   ```powershell
   Set-Location "$HOME\Documents\ChatGPT\Portfolio\plant-disease-detection-system"
   git init -b main
   git rev-parse --show-toplevel
   git remote add origin https://github.com/Vaibhavvdighe/leaflens.git
   git add app.py app_support.py inference.py ui.css motion.js samples/ .streamlit/config.toml README.md requirements.txt model_config.json verify_model.py QA_NOTES.md DEPLOYMENT.md evaluate_smoke.py test_inference.py test_app_support.py test_app_workflow.py Preview-Plant-Disease.cmd .gitignore
   git add -f model/classifier.keras
   git status --short
   git diff --cached --stat
   git commit -m "Launch LeafLens research prototype"
   git push -u origin main
   ```

   Inspect the staged files before the commit. Do not stage the parent Portfolio repository, private QA image caches, credentials or secrets. The original model is deliberately ignored unless explicitly staged; its verified size is 94,194,956 bytes (about 89.8 MiB), below GitHub's ordinary 100 MiB Git limit, but above its web uploader limit. The three unmodified example JPEGs have separate attribution in `samples/ATTRIBUTION.md`. If Git authentication or author identity is required, use the verified account and choose its desired commit identity. Do not force-push or overwrite an existing repository.

4. Connect your GitHub account at https://share.streamlit.io/. Create an app from your own repository, branch `main`, entry point `app.py`. In Advanced settings choose Python 3.11 if supported and compatible with the validated environment. Pick an available subdomain such as `leaflens` or `leaflens-vaibhav` (not reserved or verified yet).
5. Test all three one-click samples, upload a different supported healthy or diseased image, reset, check crop mismatch, download a report and test on mobile. Only frame this as an educational research prototype: the local web-sourced image smoke check matched only 1/10 top-1 dataset labels. Check output mapping, restart behavior, invalid inputs, selection of a known crop, and a deliberately incorrect crop selection (the mismatch warning must preserve the unfiltered top class and raw scores). Use only non-sensitive test images.
6. Send the actual verified deployment URL. Update homepage, work catalog, and case-study links only after the new app is demonstrably working. Update the case-study source link to the personal repository with a clear team-project attribution.

Official deployment instructions: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
