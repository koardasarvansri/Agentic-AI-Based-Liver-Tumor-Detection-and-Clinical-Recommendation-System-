# LiverVision AI - Extension Package

Agentic AI-Based Liver Tumor Segmentation, Quantification and Clinical Report Generation System.

The FCN-ResNet50 model, `ml/`, `agents/`, `/predict`, `/api/upload`, `/api/chat` are **unchanged**.
Everything new lives in `extensions/` (+ 4 templates, 2 static files).

## Only two existing files were touched (additive)
| File | Change |
|---|---|
| `app.py` | 9-line guarded block that calls `register_extensions(app)`. Delete it to get the original app back. |
| `templates/base.html` | 3 nav links (Analysis, Cases, Evaluation), shown only if the extension loaded. |
| `requirements.txt` | + `reportlab` |

## New files
```
extensions/
  __init__.py          register_extensions(app)
  paths.py             folders / DB location
  inference.py         raw 256x256 mask using the ALREADY-LOADED model
  tumor_analysis.py    area, %, bbox, centroid, regions, largest region, mm (optional)
  overlay.py           mask PNG + translucent overlay + contour + bbox
  explainer.py         Ollama explanation (+ rule-based fallback)
  report_generator.py  PDF report (ReportLab)
  case_history.py      SQLite case history + trend data
  evaluation.py        Dice, IoU, precision, recall, specificity, pixel accuracy
  routes.py            Flask blueprint (/ext/...)
templates/ analysis.html report.html cases.html evaluation.html
static/    extensions.css extensions.js overlays/ reports/
tests/     test_extensions.py
```

## Pages
| URL | Purpose |
|---|---|
| `/` | original home (unchanged) |
| `/assistant` | original Ollama assistant (unchanged) |
| `/ext/analysis` | upload -> segmentation -> quantification -> overlay -> AI explanation -> report |
| `/ext/cases` | case list, per-case history and area trend chart |
| `/ext/evaluation` | Dice/IoU/etc. from (prediction + ground truth) or (image + ground truth) |
| `/ext/report/<id>` , `/ext/report/<id>/pdf` | HTML report and PDF download |

## Run
See the commands in the chat answer, or:
```
python -m venv venv ; (activate) ; pip install -r requirements.txt
ollama serve            # separate terminal (optional but needed for AI text)
python app.py           # open http://127.0.0.1:5000
python -m unittest tests.test_extensions -v   # optional tests
```
Place `fcn_resnet50_liver_segmentation.pth` in the project root (same folder as `app.py`).

## Notes / limits
* Measurements are in **pixels at 256x256**, not mm, unless you enter a pixel spacing.
* Trend charts are measurement trends, not clinical growth claims.
* Research / educational use only - not a medical diagnosis.
