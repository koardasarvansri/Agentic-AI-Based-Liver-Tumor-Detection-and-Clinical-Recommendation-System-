# LiverVision Studio: multimodal, multi-model extension

Adds to your existing project (nothing in `app.py`, `ml/`, `agents/` was edited) a new area at **/studio**
(link "Studio" in the navbar). Your original pages (/ext/analysis, /ext/cases, /ext/evaluation, assistant) still work.

## 1. Read this first: what your model actually segments
Your dataset masks (`liver/train/*_mask.png`) outline the **whole liver organ**, not tumours (the notebook's own
title and classification report say "Liver"). So the trained FCN-ResNet50 is a **liver segmentation** model and
every area/volume it produces is **liver** size. Studio therefore labels results "Liver (organ)", and the
"tumour" option only works once a model trained on lesion masks exists (see section 5). Liver volume is a
legitimate measurement; it is just not tumour volume. Present the project that way in your review.

## 2. Guide's list vs. this build
| Item | Status |
|---|---|
| Already in your project (skipped, re-used) | 2-D area/bbox/centroid (`tumor_analysis.quantify` is re-used), overlay, case history, basic PDF, Dice/IoU/precision/recall page, Ollama explanation + chat agent |
| Video input, frame extraction, segmentation, tracking, combined report | Done. MP4/AVI/MOV/MKV/WEBM; temporal smoothing; track IDs across frames; GIF + montage. Classical tracking, **no ConvLSTM** (needs its own training data) |
| Multiple formats | Done. PNG/JPG/BMP/TIFF(16-bit, multipage)/GIF, DICOM (.dcm, multi-frame, .zip series), NIfTI (.nii/.nii.gz) |
| Multiple DL models | Architectures: U-Net, Attention U-Net, UNet++, Swin UNETR (MONAI), nnU-Net adapter + your FCN baseline. **Only usable after training** (`train_models.py`) |
| 3D view, volume cm³, dimensions, location | Done (needs pixel + slice spacing; DICOM/NIfTI headers give it). Rotatable viewer, shaded surface, projections, OBJ export |
| Explainable AI | Probability heatmap, entropy map, flip-TTA uncertainty, model-disagreement map, Grad-CAM, attention-gate map |
| Progression | Done: change in volume/extent/components, % change, mask diff, trend chart. Measurement comparison only |
| Advanced PDF report | Done: input, quality, model rationale, results, images, 3D, confidence, progression, review log, limitations, trace |
| Intelligent selection + ensemble | Done: picks best *validated* compatible model; ensemble; compare-all; evidence order GT > validation > consensus |
| Quality assessment, privacy, human-in-the-loop, uncertainty | Done (see below) |
| Tumour classification | **Not implemented**: needs a labelled dataset (benign/malignant); segmentation alone cannot tell |

CT/MRI "videos" vs ultrasound: ultrasound clips are analysed frame by frame (no volume). A CT/MRI scroll video can be
analysed as a slice sweep (tick the box and enter spacing). Real CT/MRI studies should be given as DICOM/NIfTI.

## 3. Run (no manual copying)
Double-click **RUN.bat** (Mac/Linux: `./run.sh`). It creates the environment (CPU PyTorch on Windows, using a short temporary drive
to avoid Windows long-path errors), then `setup_assets.py` **finds your files** in the usual folders: your model
`fcn_resnet50_liver_segmentation.pth`, your original `liver` dataset, and an extracted **3D-IRCADb** folder (PATIENT_DICOM + MASKS_DICOM,
or their .zip files) which is converted to the tumour dataset by `prepare_ircad_dataset.py` (never overwriting an existing liver dataset).
Searches are bounded in depth and time. Then it opens http://127.0.0.1:5000/studio. Optional: `pip install monai` (Swin UNETR).

## 4. Using it
Upload any supported file, choose model mode (auto / ensemble / compare / manual), optionally spacing, scan date and
a ground-truth mask. Result page tabs: Overview, Slice viewer (slider, edit mask), 3D & volume, Video, Explainability,
Models, Agent trace, Report & follow-up. Reuse a Case ID to follow a patient; compare two analyses at /studio/compare.
The Ollama assistant gets three extra tools (list models, run analysis, compare scans) without editing `agents/`.

## 5. Activating all models (liver and tumour)
Six architectures are integrated for **both** structures: FCN-ResNet50, U-Net, Attention U-Net, UNet++, Swin UNETR (+ nnU-Net adapter).
Nothing ships pre-trained: public liver weights (MONAI Model Zoo, nnU-Net, TotalSegmentator) are 3-D models trained on other
data and are not drop-ins for these 2-D 256x256 networks. Each model learns from data, via the **Models** page (no commands needed):

* **Liver models** (your `liver` dataset, masks = whole liver): tick models, press **Start training**. FCN-ResNet50 is already ready.
* **Tumour models**: your current dataset has liver masks only, so tumour models need CT volumes WITH tumour labels
  (label 2), e.g. free **Medical Segmentation Decathlon Task03_Liver** or LiTS. Download + unzip, then in the Tumour tab paste the
  folder path and press **Prepare dataset** (`prepare_lesion_dataset.py`: converts to slices, splits by PATIENT, keeps tumour-free liver
  slices for balance), then **Start training** for all six. With 3D-IRCADb (one patient) the split is a block split with a buffer; it reduces but does not remove same-patient leakage. In Studio choose "Liver lesion / tumour" to use them.

After training every model is benchmarked on the validation split (Dice, IoU, precision, sensitivity/recall, HD95, ms/slice) and shows
**ready** on the Models page; Compare-all-models runs them on the same scan. Command-line equivalents:
`python train_models.py --model unet [--structure tumour --data liver_tumour]`, `python benchmark_models.py [--structure tumour --data liver_tumour]`.
nnU-Net is trained with its own tools (`NNUNET_MODEL_DIR`). Not implemented: restricting tumour masks to the predicted liver (two-stage).

## 6. Quality, privacy, review
* Quality gate (blur, blank, low contrast, saturation, size): thresholds calibrated on your CT slices; heuristic.
* Privacy: raw upload deleted after conversion; filename hashed; only whitelisted metadata stored; patient ID only as a keyed hash; delete button purges a run. Text burned into pixels is **not** removed.
* Human-in-the-loop: paint/erase on any slice; automatic mask is kept; measurements, 3D and the report update.

## 7. What has and has not been verified
`python -m unittest tests.test_studio tests.test_extensions -v` runs 83 tests (no GPU/torch needed): loaders, NIfTI,
DICOM logic (duck-typed datasets), quality, metrics (HD95), measurement (exact volumes), selection, ensemble, tracking, 3D,
progression, pipeline (image/volume/video), editing, PDF, all routes, agent tools, privacy.
**Not run in the build environment** (no PyTorch/pydicom/nibabel/MONAI there): the PyTorch architectures, `train_models.py` (the Models-page trainer and the dataset converter are tested with stand-in commands / synthetic volumes),
`benchmark_models.py`, Grad-CAM/attention maps, the nnU-Net adapter, and the real pydicom/nibabel code paths. Run a 2-epoch
training and the benchmark once on your machine, and open a real DICOM, before relying on them. Tests use a fake model,
so they prove the plumbing, **not** segmentation accuracy. Measurements are research-grade estimates, not diagnosis.

## 8. Files
New: `extensions/studio/*`, `templates/studio*.html`, `static/studio.{js,css}`, `train_models.py`, `benchmark_models.py`,
`tests/test_studio.py`, `setup_assets.py`, `prepare_lesion_dataset.py`, `RUN.bat`, `run.sh`. Edited: `extensions/__init__.py` (registers Studio), `templates/base.html` (nav link),
`requirements.txt`, `.gitignore`, `tests/test_extensions.py` (one line: explicit `init_db()`).

## 9. Videos of liver tumours
Choose **Tumour**, upload the video, then say what it is: *CT/MRI scroll-through* (frames = slices: 3D + volume with spacing) or
*ultrasound/other* (frame by frame, lesion tracking, flagged out-of-domain because the models are CT-trained). Each track is a candidate lesion
followed across frames. Tumour results need trained tumour models (Models -> Tumour).

## Tumour video detection and built-in data (added)
* `dataset/videos/` holds 8 synthetic CT scroll-through videos (`manifest.json`, `gt/` true masks, `thumbs/`).
  Studio shows them as a library; `POST /studio/run-sample` analyses one for tumours and scores it against its mask.
* `extensions/studio/detection.py` turns the segmentation into a verdict (lesions persisting over >= 3 frames/slices).
* `extensions/studio/synth.py` + `build_demo_assets.py` generate/rebuild `liver/`, `liver_tumour/` and the videos.
* `extensions/studio/bootstrap.py` + `bootstrap_models.py` train every missing model on first start (FCN-ResNet50 included).
* FCN-ResNet50 can now be trained for liver too; your own `fcn_resnet50_liver_segmentation.pth` is used when it fits the architecture.
* Tests: `python -m unittest tests.test_studio tests.test_extensions tests.test_video_feature`.
