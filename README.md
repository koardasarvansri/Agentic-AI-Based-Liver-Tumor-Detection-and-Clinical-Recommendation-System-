# 🩺 Agentic AI-Based Liver Tumor Detection and Clinical Recommendation System

An AI-powered medical image analysis platform designed to support liver and liver tumor segmentation, visualization, quantification, explainable AI, and automated report generation using Deep Learning and Agentic AI.

## 📌 Project Overview

LiverVision Studio is a web-based application that analyzes medical images and videos to identify and segment liver structures and potential tumor regions.

The system integrates multiple deep learning architectures, image processing techniques, explainable AI methods, and an AI assistant to provide an interactive medical image analysis workflow.

It follows the pipeline:

**Medical Image Input → Preprocessing → Deep Learning Segmentation → Quantification → Visualization → AI Explanation → Report Generation**

## 🎯 Key Features

### 1. Medical Image Segmentation
- Liver and liver tumor segmentation.
- Multiple deep learning architectures.
- Automatic model selection based on validation performance.
- Model comparison and ensemble prediction.

### 2. Multiple Deep Learning Models
The project integrates the following architectures:

- FCN-ResNet50
- U-Net
- Attention U-Net
- UNet++
- Swin UNETR
- nnU-Net adapter

Models require appropriate training and compatible datasets before they can be used for inference.

### 3. Multiformat Medical Image Processing
Supports:
- PNG
- JPG / JPEG
- BMP
- TIFF
- GIF
- DICOM (.dcm)
- NIfTI (.nii / .nii.gz)
- ZIP-based DICOM series

### 4. Video-Based Tumor Analysis
- Upload medical videos.
- Extract and process video frames.
- Perform frame-by-frame segmentation.
- Track candidate lesions across frames.
- Generate video analysis visualizations.

### 5. Explainable AI (XAI)
Provides visual explanations using:
- Grad-CAM
- Attention maps
- Probability heatmaps
- Entropy maps
- Test-time augmentation uncertainty
- Model disagreement maps

### 6. Tumor Quantification and 3D Visualization
- Calculate segmented region area.
- Identify bounding boxes and centroids.
- Estimate volume when spacing information is available.
- Visualize segmented regions in 3D.
- Export 3D models in OBJ format.

### 7. Agentic AI Assistant
An AI-assisted component that supports:
- Model information retrieval.
- Medical image analysis assistance.
- Scan comparison.
- AI-generated explanations using Ollama.

### 8. Automated Report Generation
Generate reports containing:
- Analysis results.
- Segmentation visualizations.
- Model information.
- Confidence and uncertainty information.
- Quantitative measurements.
- Progression comparisons.
- Review information and limitations.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Frontend | HTML, CSS, JavaScript |
| Backend | Flask |
| Deep Learning | PyTorch, Torchvision |
| Image Processing | OpenCV, Pillow, NumPy |
| Medical Imaging | Pydicom, Nibabel |
| AI Assistant | Ollama |
| Visualization | Matplotlib |
| Database | SQLite |
| Report Generation | ReportLab |

## 🏗️ System Architecture

1. **Input Layer:** Accepts medical images, videos, DICOM and NIfTI files.
2. **Preprocessing Layer:** Processes images and prepares them for segmentation.
3. **Deep Learning Layer:** Applies compatible trained segmentation models.
4. **Analysis Layer:** Calculates measurements and analyzes segmented regions.
5. **Visualization Layer:** Generates overlays, heatmaps and 3D visualizations.
6. **Agentic AI Layer:** Provides AI-assisted explanations and analysis support.
7. **Reporting Layer:** Generates downloadable PDF reports.

## 📂 Project Structure

```text
LiverVision_Studio_FINAL/
│
├── app.py
├── config.py
├── requirements.txt
├── RUN.bat
├── run.sh
│
├── agents/
│   ├── liver_agent.py
│   └── tools.py
│
├── extensions/
│   ├── inference.py
│   ├── tumor_analysis.py
│   ├── evaluation.py
│   ├── explainer.py
│   ├── overlay.py
│   ├── report_generator.py
│   └── studio/
│
├── ml/
├── models/
├── templates/
├── static/
├── dataset/
├── weights/
└── tests/
```

## ⚙️ Installation and Execution

### Requirements
- Python 3.10 or later (a compatible Python environment is recommended).
- Windows / Linux / macOS.
- Internet connection for initial dependency installation.
- Ollama for local AI assistant functionality.

### Windows Setup

**Step 1:** Download or clone the repository.

**Step 2:** Extract the project folder.

**Step 3:** Open the extracted folder.

**Step 4:** Double-click:

```text
RUN.bat
```

The setup script installs dependencies, prepares the project assets and initializes missing models where configured.

**Step 5:** Open the application in your browser:

```text
http://127.0.0.1:5000/studio
```

## 📊 Model Evaluation

The project includes evaluation metrics such as:

- Dice Similarity Coefficient (DSC)
- Intersection over Union (IoU)
- Precision
- Recall / Sensitivity
- Specificity
- Pixel Accuracy
- Hausdorff Distance (HD95)

Actual model performance must be established using appropriate held-out real medical datasets.

## 🔬 Research and Innovation

The project combines multiple components into a unified medical image analysis workflow:

- Multi-model deep learning integration.
- Image and video-based segmentation.
- Explainable AI visualization.
- Automated quantitative analysis.
- Agentic AI-assisted workflows.
- 3D medical visualization.
- Automated clinical-style reporting.

## 🚀 Future Enhancements

- Integration with larger real-world medical imaging datasets.
- Improved tumor segmentation accuracy.
- Advanced tumor classification using labeled datasets.
- Integration with clinical decision-support workflows.
- Improved model optimization and inference speed.
- Further validation using real-world clinical data.

## ⚠️ Disclaimer

This project is developed for research and educational purposes. It is not a clinically validated diagnostic system and must not be used as a substitute for professional medical evaluation.

The bundled demonstration datasets are synthetic. Model performance on real patient data must be independently validated before any clinical application.

## 👩‍💻 Author

**Korada Sarvan Sri**

B.Tech – Computer Science and Engineering (Data Science)

GitHub: https://github.com/koardasarvansri

LinkedIn: https://www.linkedin.com/in/sarvan-korada-117/

---

⭐ If you find this project interesting, consider starring the repository!
