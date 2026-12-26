'''
Damage Forest

Predicts from the red channel alone which nuclei are damaged. The green channel
is only used for training, to label the nuclei.

Train on a folder of images and save the model:

    python Dataset_Generator/Damage_Forest.py train Manning_Simple

Predict the nuclei of new images, which do not need a green channel:

    python Dataset_Generator/Damage_Forest.py predict path/to/images

An image is either a pair of files named ..._TxRED.tif (nuclei) and ..._FITC.tif
(foci), or a single file with the nuclei in red and the foci in green.
'''

import argparse
import contextlib
import io
import os
import re
import warnings
from concurrent.futures import ProcessPoolExecutor

import cv2
import joblib
import mahotas
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import kurtosis, skew
from skimage.measure import regionprops
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from Dataset_Generator import Classify_Image, detect_FOCI, detect_NUCLEI, find_background
from evaluation import frameFolds, reportMetrics


MODEL_FILE = "damage_forest.joblib"
PREDICTIONS_FILE = "damage_predictions.csv"

# Every image is scaled until its median nucleus is this wide, in pixels.
# Otherwise the texture would depend on the magnification.
NUCLEUS_WIDTH = 24
# Nuclei with fewer pixels than this after scaling have no texture to measure
MIN_PIXELS = 40

# Columns that describe a nucleus, but are no measurement for the forest
INFO = ["Image", "Position", "X", "Y", "True Classification"]


# ### Images

# List the images of a folder as (name, red file, green file or None)
def find_images(folder):
    if not os.path.exists(folder):
        raise SystemExit("There is no folder or image at " + folder)
    if os.path.isfile(folder):
        files = [folder]
    else:
        files = sorted(os.path.join(root, file) for root, _, names in os.walk(folder) for file in names)

    images = []
    for file in files:
        name, extension = os.path.splitext(os.path.basename(file))
        if extension.lower() not in (".tif", ".tiff", ".png", ".jpg", ".jpeg") or name.endswith("_FITC"):
            continue
        green = file
        if name.endswith("_TxRED"):
            name = name[:-len("_TxRED")]
            green = file.replace("_TxRED", "_FITC")
            if not os.path.isfile(green):
                green = None
        images.append((name, file, green))
    return images


# Images of one position show the same cells at another time. Those have to stay
# together, or the forest is tested on cells it has already seen.
def find_position(name):
    match = re.match(r"(Well[A-Z]\d+)_.*_(XY\d+)", name)
    return match[1] + "_" + match[2] if match else name


# ### Measurements

# Label the nuclei by their foci
def label_nuclei(nuclei, green):
    foci, dehazed = detect_FOCI(green)
    overlay = np.zeros(green.shape + (3,), dtype=np.uint8)
    overlay[..., 0] = foci
    overlay[..., 1] = dehazed
    overlay[..., 2] = 255

    classes = {}
    for nucleus, box in enumerate(ndi.find_objects(nuclei), 1):
        if box is not None:
            box = tuple(slice(max(side.start - 1, 0), side.stop + 1) for side in box)
            crop = overlay[box].copy()
            crop[nuclei[box] != nucleus] = 0
            classes[nucleus] = Classify_Image(crop)
    return classes


# Measure the brightness and texture of one nucleus.
# signal = brightness above the background, mask = the pixels of the nucleus
def measure_texture(signal, mask):
    brightness = max(np.median(signal[mask]), 1)
    # brightness relative to the nucleus itself, so that dim and bright nuclei compare
    relative = signal / brightness
    depth = ndi.distance_transform_edt(mask)
    # the rim is blurred, so the texture is measured inside of it
    inside = depth > 2.5
    if inside.sum() < 20:
        inside = depth > 1
    if not inside.any():
        inside = mask

    values = relative[inside]
    measured = {"Brightness": brightness, "Total Signal": float(signal[mask].sum()),
                "Variation": values.std() / values.mean()}
    with warnings.catch_warnings():
        # overexposed nuclei are flat, so these two are not precise for them
        warnings.simplefilter("ignore", RuntimeWarning)
        measured["Skewness"] = skew(values)
        measured["Kurtosis"] = kurtosis(values)
    for percent in (5, 25, 75, 95, 99):
        measured["Percentile {}".format(percent)] = np.percentile(values, percent)

    # spots and holes of four sizes, as the difference between two blurred versions
    filled = np.where(mask, relative, 1.)
    for size in (0.7, 1.2, 2, 3.2):
        spots = cv2.GaussianBlur(filled, (0, 0), size) - cv2.GaussianBlur(filled, (0, 0), size * 1.6)
        measured["Spots {} Spread".format(size)] = spots[inside].std()
        measured["Spots {} Brightest".format(size)] = np.percentile(spots[inside], 98)
        measured["Spots {} Darkest".format(size)] = np.percentile(spots[inside], 2)

    down, right = np.gradient(cv2.GaussianBlur(relative, (0, 0), 1))
    gradient = np.hypot(down, right)
    measured["Gradient Inside"] = gradient[inside].mean()
    measured["Gradient Edge"] = gradient[(depth > 0) & (depth <= 2.5)].mean()

    # brightness of the outer, middle and inner ring
    share = depth / depth.max()
    for ring, low, high in (("Outer", 0, 0.33), ("Middle", 0.33, 0.66), ("Inner", 0.66, 1.01)):
        pixels = (share > low) & (share <= high) & mask
        measured[ring + " Ring"] = relative[pixels].mean() if pixels.any() else 1.

    # Haralick texture between neighbouring pixels, and between pixels further apart
    levels = np.zeros(mask.shape, dtype=np.uint8)
    levels[inside] = np.clip(1 + (relative[inside] - 0.4) / 1.2 * 30, 1, 31).astype(np.uint8)
    for distance in (1, 3):
        try:
            haralick = mahotas.features.haralick(levels, ignore_zeros=True, distance=distance).mean(axis=0)
        except ValueError:  # the nucleus is too small for this distance
            haralick = np.zeros(13)
        for index, value in enumerate(haralick):
            measured["Haralick {} {}".format(distance, index)] = value
    return measured


# Find and measure all nuclei of an image. Without a green channel they get no label.
def measure_nuclei(red, green=None):
    with contextlib.redirect_stdout(io.StringIO()):
        nuclei, numbers = detect_NUCLEI(red)
    nuclei = nuclei.astype(np.int32)
    if len(numbers) == 0:
        return []

    classes = label_nuclei(nuclei, green) if green is not None else {}
    signal = np.maximum(red.astype(np.float32) - find_background(red), 0)
    regions = regionprops(nuclei)
    scale = NUCLEUS_WIDTH / np.median([region.equivalent_diameter_area for region in regions])
    centers = np.array([region.centroid for region in regions]) * scale

    rows = []
    for region, center in zip(regions, centers):
        top, left, bottom, right = region.bbox
        box = (slice(max(top - 8, 0), bottom + 8), slice(max(left - 8, 0), right + 8))
        nucleus = cv2.resize(signal[box], None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        mask = (nuclei[box] == region.label).astype(np.float32)
        mask = cv2.resize(mask, (nucleus.shape[1], nucleus.shape[0])) > 0.5
        if mask.sum() < MIN_PIXELS:
            continue

        row = {"X": round(region.centroid[1], 1), "Y": round(region.centroid[0], 1),
               "True Classification": classes.get(region.label),
               "Area": mask.sum(), "Eccentricity": region.eccentricity, "Solidity": region.solidity,
               "Extent": region.extent, "Roundness": 4 * np.pi * region.area / max(region.perimeter, 1) ** 2,
               "Major Axis": region.axis_major_length * scale, "Minor Axis": region.axis_minor_length * scale,
               "Overexposed": float((red[nuclei == region.label] >= 250).mean())}
        row.update(measure_texture(nucleus, mask))

        # how crowded it is around the nucleus
        distances = np.sort(np.hypot(*(centers - center).T))[1:]
        row["Nearest Nucleus"] = distances[0] if len(distances) else 500
        row["Nuclei Nearby"] = int((distances < 3 * NUCLEUS_WIDTH).sum())
        row["Nuclei Around"] = int((distances < 6 * NUCLEUS_WIDTH).sum())
        rows.append(row)

    # compare every nucleus with the others in the same image
    for column in ("Area", "Brightness", "Total Signal", "Variation", "Gradient Edge"):
        median = np.median([row[column] for row in rows]) if rows else 0
        for row in rows:
            row["Relative " + column] = row[column] / max(median, 1e-6)
    return rows


# Measure the nuclei of one entry of find_images
def measure_image(image):
    name, red_file, green_file = image
    red = cv2.imread(red_file)
    green = cv2.imread(green_file) if green_file else None
    # without its green channel, a damaged nucleus would count as healthy
    if red is None or (green_file and green is None):
        return None
    rows = measure_nuclei(red[..., 2], green[..., 1] if green is not None else None)
    return [dict(row, Image=name, Position=find_position(name)) for row in rows]


# Measure the nuclei of all images, a few images at a time
def measure_images(images):
    rows = []
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        for number, (image, found) in enumerate(zip(images, pool.map(measure_image, images)), 1):
            if found is None:
                print("[{}/{}] {}: not a readable image, skipping".format(number, len(images), image[0]))
                continue
            print("[{}/{}] {}: {} nuclei".format(number, len(images), image[0], len(found)), flush=True)
            rows += found
    if not rows:
        raise SystemExit("No nuclei found.")
    return pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)


# ### Forest

def new_forest():
    # damaged nuclei are rare, so they are weighted to count as much as the healthy ones
    return RandomForestClassifier(n_estimators=750, min_samples_leaf=5, max_features="sqrt",
                                  class_weight="balanced_subsample", n_jobs=-1, random_state=0)


# Damage score of every nucleus, from 0 (healthy) to 1 (damaged)
def damage_scores(forest, X):
    classes = list(forest.classes_)
    if True not in classes:
        return np.zeros(len(X))
    return forest.predict_proba(X)[:, classes.index(True)]


# Train the forest on a folder of images, test it on positions it has not seen, and save it
def train(folder, model_file=MODEL_FILE):
    images = [image for image in find_images(folder) if image[2] is not None]
    if not images:
        raise SystemExit("No images with a green channel found in " + folder)
    nuclei = measure_images(images)

    features = [column for column in nuclei.columns if column not in INFO]
    X = nuclei[features].fillna(0).astype(float)
    damaged = (nuclei["True Classification"] == "Damaged").to_numpy()
    if nuclei["Position"][damaged].nunique() < 2 or damaged.all():
        raise SystemExit("Need healthy nuclei, and damaged nuclei from at least 2 positions, to train.")

    scores = np.zeros(len(nuclei))
    for train_rows, test_rows in frameFolds(nuclei["Position"]):
        forest = new_forest().fit(X.iloc[train_rows], damaged[train_rows])
        scores[test_rows] = damage_scores(forest, X.iloc[test_rows])

    # Call as many nuclei damaged as there really are. A limit of 0.5 would
    # miss nearly all of them, because damaged nuclei are rare.
    limit = np.sort(scores)[-damaged.sum()]

    print("\n{} nuclei from {} positions, {} damaged".format(len(nuclei), nuclei["Position"].nunique(), damaged.sum()))
    print("Results on positions the forest was not trained on:")
    reportMetrics(np.where(damaged, 0, 1), np.where(scores >= limit, 0, 1))
    print("AUC (0.5 = guessing, 1 = perfect): {:.3f}".format(roc_auc_score(damaged, scores)))

    joblib.dump({"forest": new_forest().fit(X, damaged), "features": features, "limit": limit}, model_file)
    print("Saved the forest, trained on all nuclei, to " + model_file)


# Predict the nuclei of a folder of images, or of a single image
def predict(folder, model_file=MODEL_FILE, output=PREDICTIONS_FILE):
    if not os.path.isfile(model_file):
        raise SystemExit("There is no model at {}. Train one first.".format(model_file))
    model = joblib.load(model_file)
    images = [(name, red, None) for name, red, _ in find_images(folder)]
    if not images:
        raise SystemExit("No images found in " + folder)
    nuclei = measure_images(images)

    scores = damage_scores(model["forest"], nuclei[model["features"]].fillna(0).astype(float))
    report = nuclei[["Image", "X", "Y"]].copy()
    report["Damage Score"] = scores.round(3)
    report["Prediction"] = np.where(scores >= model["limit"], "Damaged", "Healthy")
    report.to_csv(output, index=False)
    print("\n{} of {} nuclei look damaged. Saved to {}".format((scores >= model["limit"]).sum(), len(report), output))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict damaged nuclei from the red channel")
    parser.add_argument("action", choices=["train", "predict"])
    parser.add_argument("folder", help="folder with images")
    parser.add_argument("--model", default=MODEL_FILE, help="where the model is stored (default: %(default)s)")
    parser.add_argument("--output", default=PREDICTIONS_FILE, help="where predictions are stored (default: %(default)s)")
    arguments = parser.parse_args()
    if arguments.action == "train":
        train(arguments.folder, arguments.model)
    else:
        predict(arguments.folder, arguments.model, arguments.output)
