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
git clone https://github.com/harmohitsingh123/smart-nuclei.git
cd smart-nuclei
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

```bash
pip install -r requirements.txt
```

`pymrmr` (feature selection) is built from source, so it needs a C++ compiler and has to be installed after the rest:

```bash
pip install --no-build-isolation pymrmr
```

Without TensorFlow the notebook skips the ResNet and runs the ensemble without its scores. Without `pymrmr` it skips the feature reduction. Everything else still runs.

`Segmentation_Analysis/Meanshift.py` also needs [pymeanshift](https://github.com/fjean/pymeanshift), which has to be installed from its own repository. Nothing else uses it.

---

### ✅ Step 4: Prepare Dataset

1. Download [Manning_Simple](https://www.kaggle.com/coffeeoverflow/manning-simple) and unpack it next to the notebook as `Manning_Simple/`, with one folder per well. Each well holds pairs of images named `..._XY1..._TxRED.tif` (nuclei) and `..._XY1..._FITC.tif` (foci).
2. Run the notebook up to "Convert Raw Dataset to Overlayed Images". It writes the combined images to `Organized/`.
3. Copy one overlay image per position into `Dataset/`. Using a single image per position avoids counting the same cell twice.

Use at least 2 images, and preferably 10 or more: the nuclei of one image always stay together in training or in testing.

The movies ([part 1](https://www.kaggle.com/coffeeoverflow/manning-movie1-part1), [Movie2](https://www.kaggle.com/coffeeoverflow/manning-movie2)) can be combined with `sortMovies` and `sortMovies2` in the same cell.

---

### ✅ Step 5: Run the Pipeline

```bash
jupyter notebook MQP_Pipeline.ipynb
```

Run the remaining cells in order. They will:

* Detect, crop and normalize nuclei
* Extract features and label each nucleus from its foci
* Train and test the classifiers
* Save the reports and output images

The ResNet part trains 40 networks (4 image types × 10 folds), so it is slow without a GPU.

---

### ✅ Step 6: View Outputs

* Cropped nuclei → `Crops/`
* Feature images → `HOG/`, `LOG/`, `Gabor/`
* Features and labels → `dataset_report.csv`
* CNN scores per image type → `resnet_test_0.csv` to `resnet_test_3.csv`
* Features, labels and final predictions → `dataset_ensable_predclasses.csv`
* Image grids → `Damaged.png`, `Undamaged.png`
* Trained Damage Forest → `damage_forest.joblib`

A nucleus is labeled `Damaged` if it contains at least one green spot (focus) that is clearly brighter than its surroundings. An even green haze does not count. The limit is `FOCI_CONTRAST`.

Every score is printed next to the accuracy of always guessing the larger class. A model is only useful if it beats that number.

---

## 🌲 Finding Damaged Nuclei

`Damage_Forest.py` is the best model in this project. It predicts damage from the red channel alone, and needs no GPU, no TensorFlow and no overlay images.

**1. Train it** on a folder of images, for example the unpacked `Manning_Simple/`:

```bash
python Dataset_Generator/Damage_Forest.py train Manning_Simple
```

It tests itself on positions it has not seen, prints the scores and saves the forest as `damage_forest.joblib`.

**2. Predict new images.** They only need the red channel (`..._TxRED.tif`):

```bash
python Dataset_Generator/Damage_Forest.py predict path/to/images
```

`damage_predictions.csv` then lists every nucleus with its image, its position, a damage score from 0 to 1, and `Damaged` or `Healthy`.

An image is either a pair of files named `..._TxRED.tif` and `..._FITC.tif`, or a single file with the nuclei in red and the foci in green. Images of the same well and `XY` position stay together in training or in testing. Files with other names count as one position each, so use only one image per position for those.

**How good is it?** Trained on 280 images from 70 positions of `Manning_Simple` and tested on 78 images from 26 other positions (1518 nuclei, 80 of them damaged):

| | Result |
| --- | --- |
| AUC (0.5 = guessing, 1 = perfect) | 0.755 |
| Nuclei called `Damaged` | 91 |
| Of those, really damaged | 27 (guessing would give about 5) |
| Damaged nuclei it missed | 53 of 80 |

So use the score to choose which nuclei to look at first, not as a final answer. Always answering `Healthy` still has a higher accuracy (94.7% against 92.3%), because damaged nuclei are rare.

It needs many images. Trained on only 26 images with 16 damaged nuclei, it did not find any of them.

---

## 🧪 Running the Scripts Instead

`Dataset_Generator/` holds the same pipeline as separate scripts. Run them in this order, from the folder that contains `Dataset/`:

```bash
python Dataset_Generator/Dataset_Generator.py
python Dataset_Generator/CNN_Prob_Generator.py
python Dataset_Generator/Random_Forest_CNN_Ensable.py
python Dataset_Generator/PCA.py
```

`Random_Forest.py` (no CNN), `mRMR.py` and `imageprocessor.py` are optional extras.

The segmentation and classification analysis scripts compare results with hand-labeled masks. They expect `Manning_Simple/Overlay/<frame>/`, holding a `Masks/` folder and the image.

The scripts in `Processing_Scripts/` and `Feature_Analysis/` take an image as argument, for example:

```bash
python Feature_Analysis/Texture_Features.py path/to/nucleus.tif
```

---

## 📂 Project Structure

```
├── MQP_Pipeline.ipynb         # the full pipeline
├── Dataset_Generator/         # the pipeline as scripts, and earlier reports
├── Classification_Analysis/   # foci labels compared with hand-labeled masks
├── Segmentation_Analysis/     # comparison of segmentation methods, U-Net
├── Feature_Analysis/          # single features, for one image
├── Processing_Scripts/        # image processing experiments
├── requirements.txt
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
