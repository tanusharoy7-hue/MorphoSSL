# MorphoSSL — R4 Research Track
**Tanusha Roy and Tanya Rai**

**Important:** This package contains an experimentally completed **synthetic microscopy pilot** and a runnable **real PathMNIST classification extension**. It is not yet validated on actual histopathological images. The real dataset download returned HTTP 403 from the development workspace. No real-image performance is claimed. The synthetic data are computer-generated shapes and textures, not human tissue, and the app is not a medical diagnostic tool.

## Research question and approach
Can a neural encoder learn label-efficient morphology features by predicting the latent representation of a withheld spatial region? A 7×7 RGB neighborhood is masked in the center (3×3); a 196→64→32 encoder and 32→12 predictor learn to predict fixed PCA targets fitted on unlabeled training pixels. Compare an identically initialized frozen random encoder to the SSL encoder. Both append observed center RGB downstream, use a 70-D mean/std pooled feature classification head, and a 35-D pixel segmentation head. Each label budget uses matched class-balanced subsets; the subset need not be nested across budgets. A full world model with temporal/environmental dynamics is not implemented, only static spatial prediction inspired by predictive representation learning.

## Included files
- `model.py`: synthetic data generator, patch extraction, masking, explicit neural backpropagation and PCA-target pretraining.
- `train.py`: three-seed paired synthetic evaluation with 1%, 5%, 15%, 100% labeled budgets.
- `figures.py`: regenerate summary CSV, charts, exact synthetic arrays.
- `results/`: six checkpoints and matching downstream head files, raw results JSON, loss logs, generated dataset with masks, plots and local API smoke-test output.
- `pathmnist_experiment.py`: optional real PathMNIST classification experiment; code path tested on a synthetic fixture, not actual PathMNIST.
- `app.py`, `static/index.html`: educational local web demo of both encoders on held-out synthetic tiles.
- `test_app.py`: HTTP smoke tests; `Dockerfile`: optional container deployment.
- `VIVA_GUIDE.md`: review and submission checklist.

## Run the demo
Extract ZIP, open the inner `MorphoSSL` folder in VS Code and run:
    python -m venv .venv

Windows PowerShell: `.venv\Scripts\Activate.ps1`
macOS/Linux: `source .venv/bin/activate`

    python -m pip install -r requirements.txt
    python -m uvicorn app:app --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000. Choose a tile ID (0 through 179) and random or SSL encoder, view predicted morphology, ground-truth mask, predicted mask and overlay. The demo uses seed 11's 5%-label heads. No patient data upload is supported.
From a second terminal run `python test_app.py http://127.0.0.1:8000`. Local API tests passed (homepage, both models, valid/invalid requests, mask parity, PNG sizes and Dice recomputation); browser rendering and public hosting have not been independently verified.

## Repeat the completed synthetic experiment
Set OPENBLAS_NUM_THREADS=1 for CPU efficiency (PowerShell: `$env:OPENBLAS_NUM_THREADS="1"`; Linux/macOS: `export OPENBLAS_NUM_THREADS=1`).
    python train.py --seed 11
    python train.py --seed 22
    python train.py --seed 33
    python figures.py

This will overwrite the included results; preserve them if comparing reproducibility. Exact output may vary slightly with numerical libraries. Tested in Python 3.12, NumPy 2.3.5, scikit-learn 1.8.0. Simulated dataset: 600 train tiles labeled by renderer only for downstream tasks, 180 independently generated test tiles. `synthetic_dataset.npz` includes uint8 RGB, binary masks, and class IDs. No external data, model weights, API keys or service subscriptions.

## Required real histopathology experiment (still pending)
1. Download the 28×28 `pathmnist.npz` archive (~206 MB) from the official MedMNIST v2 record: https://zenodo.org/records/5208230 (dataset MD5 a8b06965200029087d5bd730944a56c1). Source paper: https://doi.org/10.1038/s41597-022-01721-8. PathMNIST is CC BY 4.0; attribution required. Place the file in the inner project folder. Do not use private patient images.
2. Run the following in the project terminal:
    python pathmnist_experiment.py --data pathmnist.npz --seed 11
    python pathmnist_experiment.py --data pathmnist.npz --seed 22
    python pathmnist_experiment.py --data pathmnist.npz --seed 33
   The real-image script samples 1200 official train images without labels for pretraining and uses official test tiles (balanced subset of up to 100 per class). Heads train with 2, 10, 30 and 100 labels per real tissue class. It saves independent JSONs in results/pathmnist_real/. For shorter compute, adjust --unlabeled / --test-per-class but disclose settings. The benchmark script is **classification only** because PathMNIST lacks pixel-level nucleus labels. Real segmentation requires a separate appropriately licensed annotated dataset.
3. Report only values actually measured. Update the paper with the real experiment settings, results and limitations; do not reuse synthetic values as real performance. The manual says classification and/or segmentation, so a real classification evaluation may suffice if the instructor accepts the scope.

## Synthetic results (three seeds)
Classification accuracy at 1%, 5%, 15%, 100% labels: baseline 36.11%, 51.48%, 60.37%, 74.44%; SSL 37.04%, 54.44%, 62.96%, 75.93%. At 5%, Dice 97.77% baseline vs 97.76% SSL. Pretext held-out latent MSE: random 1.959, zero predictor 1.053, SSL 0.602. These are synthetic pilot results, with no clinical implication. Synthetic segmentation is near-ceiling due to strong simple color cues; no practically meaningful SSL segmentation gain was observed. The sample standard deviations, IoU, macro F1 and all individual results are in results/.

## Data, license and privacy
The synthetic generator is included; no external dataset terms apply to the included tiles. The team should confirm redistribution rights before public code release. Library dependencies: NumPy (BSD-3-Clause), SciPy (BSD-3-Clause), scikit-learn (BSD-3-Clause), Matplotlib (Matplotlib license), Pillow (MIT-CMU), FastAPI (MIT), Uvicorn (BSD-3-Clause). Official sources: https://numpy.org/ ; https://scipy.org/ ; https://scikit-learn.org/ ; https://matplotlib.org/stable/project/license.html ; https://python-pillow.org/ ; https://fastapi.tiangolo.com/ ; https://www.uvicorn.org/. No private data or secrets.

## GitHub and deployment — author actions required
Teacher requires public repo, meaningful contributions, working URL. Neither was created. Create a GitHub repo, review the code and commit meaningful changes. In the inner project folder:
    git init
    git add .
    git commit -m "Add reviewed MorphoSSL research pilot"
    git branch -M main
    git remote add origin <YOUR_REPOSITORY_URL>
    git push -u origin main
Connect the repository to a Python/container hosting platform that supports your account and resource needs. Build `pip install -r requirements.txt`, start `uvicorn app:app --host 0.0.0.0 --port $PORT` or use the included Dockerfile. Test /health, both encoder choices, and the actual page with a browser; run test_app.py with your public URL. Record URLs only after successful tests. Do not present the local URL as public. Record a short demo if the instructor requires/recommends one.

## Academic integrity
ChatGPT contributed to coding, experiment execution, figures and research writing. Review, test and understand all submitted materials; record the author's actual contributions. AI assistance is prohibited during live viva modification. All reported numerical results come from the included synthetic runs; they must not be described as results on real tissue. The instructor should verify whether a synthetic pilot is acceptable or whether real-image classification results are required first.
