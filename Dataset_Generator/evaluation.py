import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold

'''
Evaluation

Shared by the classifier scripts, so they all use the same folds and metrics.

Classes: 0 = Damaged (the positive class), 1 = Healthy
'''


# Split the nuclei into folds, keeping every nucleus of a frame in the same fold.
# Nuclei from one frame look alike, so splitting them between train and test
# makes the results look better than they are.
def frameFolds(frames, splits=10):
    frames = np.asarray(frames)
    splits = min(splits, len(np.unique(frames)))
    if splits < 2:
        raise ValueError("Need nuclei from at least 2 frames to cross validate")
    return list(GroupKFold(n_splits=splits).split(frames, groups=frames))


def _ratio(top, bottom):
    return top / bottom if bottom > 0 else float("nan")


# Calculate metrics from a confusion matrix (rows = actual, columns = predicted)
def calcMetrics(cm):
    TP, FN = cm[0, 0], cm[0, 1]
    FP, TN = cm[1, 0], cm[1, 1]

    fscore = _ratio(2 * TP, 2 * TP + FP + FN)
    FNR = _ratio(FN, TP + FN)  # false negative rate: damaged nuclei that were missed
    FDR = _ratio(FP, TP + FP)  # false discovery rate: "damaged" calls that were wrong
    SPC = _ratio(TN, TN + FP)  # specificity
    ACC = _ratio(TP + TN, TP + FP + FN + TN)

    return fscore, FNR, FDR, SPC, ACC


# Print and return the metrics of the pooled out-of-fold predictions.
# Pooling avoids averaging over folds that have few or no damaged nuclei.
def reportMetrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fscore, FNR, FDR, SPC, ACC = calcMetrics(cm)

    print("Confusion matrix (rows = actual, columns = predicted, order = Damaged, Healthy):")
    print(cm)
    print("F-score: " + str(fscore))
    print("Accuracy: " + str(ACC))
    print("Accuracy of always guessing the larger class: " + str(cm.sum(axis=1).max() / cm.sum()))
    print("False Negative Rate: " + str(FNR))
    print("Specificity: " + str(SPC))
    print("False Discovery Rate: " + str(FDR))

    return fscore, FNR, FDR, SPC, ACC
