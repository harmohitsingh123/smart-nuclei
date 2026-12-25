import cv2
import os
import numpy as np

'''
Compute the mAP of a given dataset of groundtruths and masks. 



'''

# Compute the number of pixels in the union between two images
def union(img1,img2):
    img1_bg = cv2.bitwise_or(img1, img2)
    uni = (img1_bg != 0).sum()
    return uni


# compute the number of pixels in the intersection between two images
def intersection(img1,img2):
    img1_bg = cv2.bitwise_and(img1, img2)
    inter = (img1_bg != 0).sum()
    return inter


# compute the average precision given a list of IOUs
def AveragePrecision(list,tp):
    TP = 0
    FP = 0
    for iou in list:
        # If Here pvoc has contant 0.5 tp
        if iou >= tp:
            TP += 1
        else:
            FP += 1
    AP = TP/(TP+FP)
    return AP


# Match every mask to at most one ground truth, best overlaps first,
# and return one IOU per mask (0 if it has no ground truth left to match)
def matchIOUs(groundtruths,masks):
    gt_images = [cv2.imread(gt, 0) for gt in groundtruths]

    pairs = []
    for m, mask in enumerate(masks):
        img1 = cv2.imread(mask, 0)
        for g, img2 in enumerate(gt_images):
            intersect = intersection(img1, img2)
            if intersect > 0:
                pairs.append((intersect / union(img1, img2), m, g))
    pairs.sort(reverse=True)

    ious = [0] * len(masks)
    used = set()
    for iou, m, g in pairs:
        if ious[m] == 0 and g not in used:
            ious[m] = iou
            used.add(g)
    return ious


# mean of the average precision over the IOU thresholds 0.1, 0.2, ... 0.9
def main(groundtruths,masks):
    if len(masks) == 0:
        return 0

    Dataset_IOU = matchIOUs(groundtruths, masks)
    thresholds = np.arange(1, 10) / 10
    return sum(AveragePrecision(Dataset_IOU, tp) for tp in thresholds) / len(thresholds)


if __name__ == '__main__':
    groundtruthfolder = "./GroundTruths"
    masksfolder = "./Masks"

    groundtruths = os.listdir(groundtruthfolder)

    groundtruths = [os.path.join(groundtruthfolder,x) for x in groundtruths]

    masks = os.listdir(masksfolder)
    masks = [os.path.join(masksfolder,x) for x in masks]

    mAP = main(groundtruths,masks)
    print(mAP)
