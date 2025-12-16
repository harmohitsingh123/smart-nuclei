# 🧬 DNA Damage Detection Using Machine Learning

## 📌 Project Overview

This project implements an **end-to-end image analysis pipeline** to automatically detect and classify cell nuclei as **Damaged** or **Undamaged** from fluorescence microscopy images using **image processing, feature extraction, and deep learning**.

---

## 🔄 Step-by-Step Working of the Pipeline

### 1️⃣ Input Image Acquisition

* The pipeline takes **microscopy RGB images** as input.
* Images are read from the `Dataset/` directory.
* Red and Green channels are extracted for nuclei and DNA damage (foci) detection.

---

### 2️⃣ Nuclei Detection & Segmentation

* Cell nuclei are detected using **image thresholding and morphological operations**.
* Each nucleus is labeled individually using connected component analysis.
* Contours are extracted to isolate **single nuclei**.

---

### 3️⃣ Cropping Individual Nuclei

* Each detected nucleus is cropped using its bounding box.
* Cropped nuclei are stored in the `Crops/` directory.
* This ensures that each nucleus is processed independently.

---

### 4️⃣ Nuclei Normalization

* Each cropped nucleus is:

  * Rotated using its **major axis orientation**
  * Padded to a fixed size
  * Upscaled using bilinear interpolation
* This normalization improves classification consistency.

---

### 5️⃣ Feature Extraction

For each nucleus, multiple features are extracted:

* **Shape Features**

  * Area, Aspect Ratio, Solidity, Eccentricity, Roundness
* **Texture Features**

  * Haralick Features
  * Local Binary Patterns (LBP)
  * Zernike Moments
* **Image-Based Features**

  * Histogram of Oriented Gradients (HOG)
  * Laplacian of Gaussian (LoG)
  * Gabor Wavelet Responses

Extracted features are saved in a structured CSV file.

---

### 6️⃣ Classification (Damaged vs Undamaged)

* A **CNN (ResNet-based model)** is used to classify each nucleus.
* Output classes:

  * `0 → Damaged`
  * `1 → Undamaged`
* Classification results are stored along with extracted features.

---

### 7️⃣ Dataset Generation

* All nuclei features and labels are compiled into `dataset_report.csv`.
* This dataset is used for training, testing, and analysis.

---

### 8️⃣ Model Evaluation

* The pipeline evaluates performance using:

  * Accuracy
  * F1-Score
  * False Negative Rate (FNR)
  * Specificity (SPC)
* Confusion matrices are generated to analyze results.

---

### 9️⃣ Visualization

* PCA (Principal Component Analysis) is used to visualize feature separation.
* Damaged and undamaged nuclei are displayed as **image grids** for qualitative analysis.

---

## ⚙️ How to Run the Project

### ✅ Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

---

### ✅ Step 2: Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

---

### ✅ Step 3: Install Required Dependencies

---

### ✅ Step 4: Prepare Dataset

* Place input microscopy images inside the `Dataset/` folder.
* Supported formats: `.jpg`, `.png`, `.tif`

(Sample dataset:
Manning_Movie1: https://www.kaggle.com/coffeeoverflow/manning-movie1-part1
Manning_Movie2: https://www.kaggle.com/coffeeoverflow/manning-movie2
Manning_Simple: https://www.kaggle.com/coffeeoverflow/manning-simple
)
---

### ✅ Step 5: Run the Pipeline

```bash
MQP_Pipeline
```
This will:

* Detect nuclei
* Crop and normalize images
* Extract features
* Classify nuclei
* Generate CSV reports
* Save output images

---

### ✅ Step 6: View Outputs

* Cropped nuclei → `Crops/`
* Feature images → `HOG/`, `LOG/`, `Gabor/`
* Dataset CSV → `dataset_report.csv`
* Visualization outputs → auto-generated figures

---

## 🧪 Optional: Run Jupyter Notebook

```bash
pip install notebook
jupyter notebook
```

Open the main notebook and run cells sequentially.

---

## 📂 Project Structure

```
├── Dataset/
├── Crops/
├── HOG/
├── LOG/
├── Gabor/
├── dataset_report.csv
├── requirements.txt
├── main.py / pipeline.ipynb
└── README.md
```

---

## 🛠 Technologies Used

* Python
* OpenCV
* NumPy, Pandas
* scikit-image, scikit-learn
* TensorFlow / Keras
* Matplotlib

---
