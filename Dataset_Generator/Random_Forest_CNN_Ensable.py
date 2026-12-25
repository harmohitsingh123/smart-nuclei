from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import numpy as np
import os
from sklearn.feature_selection import SelectFromModel
from csv import writer
from evaluation import frameFolds, reportMetrics
from skimage.transform import resize
import cv2


'''

Resnet + Random Forest


This is just random forest but it reads the RESNET probability too.
'''


def appendDFToCSV_void(df, csvFilePath, head):
    # if doesnt exist then make one
    if not os.path.isfile(csvFilePath):
        # print(head.shape)
        head = np.reshape(head, (1, -1))
        np.savetxt(csvFilePath, np.reshape(head,(1,-1)), delimiter=",", fmt='%s')
    list_of_elem = np.reshape(df, (-1, 1))
    # Open file in append mode
    with open(csvFilePath, 'a+', newline='') as write_obj:
        # Create a writer object from csv module
        csv_writer = writer(write_obj)
        # Add contents of list as last row in the csv file
        csv_writer.writerow(list_of_elem)




report_location = "featureselection_2d.csv"
if os.path.isfile(report_location):
    os.remove(report_location)
# NOTE we do not need to scale the features as we are using a decision based algorithm


dataset = pd.read_csv("./Dataset_ensable_new.csv")

clone = dataset.copy(deep=True)


dataset= dataset.replace("Healthy",1)
dataset = dataset.replace("Damaged",0)

meta_headers = ['Cropped Frame','Original Frame', "HOG","Laplace of Gaussian","Gabor Wavelet","Centroid_x","Centroid_y"]
SIFT = dataset.filter(regex=("SIFT.*"))


LBP = dataset.filter(regex=("Linear Binary Patterns.*"))
dataset.drop(SIFT, axis=1, inplace=True)
dataset.drop(LBP, axis=1, inplace=True)
ZLM = dataset.filter(regex=("Zernlike Moments.*"))
dataset.drop(ZLM, axis=1, inplace=True)
# meta_data = dataset.filter(meta_headers, axis=1)



frames = dataset['Original Frame']
meta_data = dataset.filter(meta_headers, axis=1)
dataset.drop(meta_headers, axis=1, inplace=True)



dataset = dataset.fillna(0)


# 0 = Damaged, 1 = Healthy
y = dataset['True Classification'].astype(int).to_numpy()
dataset.drop(labels=['True Classification'], axis=1,inplace = True)

head = np.array(dataset.columns.values)

X = dataset.to_numpy(dtype=float)

max_features = min(X.shape[1],X.shape[0])

# Every prediction is stored at the row it belongs to
pred_classifications = np.empty(len(y), dtype=int)

for train, test in frameFolds(frames):
    regressor = RandomForestClassifier(n_estimators=100, random_state=2, max_depth=10, criterion='gini', max_features=max_features)
    regressor.fit(X[train], y[train])
    pred_classifications[test] = regressor.predict(X[test])

reportMetrics(y, pred_classifications)

clone["Pred Classifications"] = pred_classifications
clone.to_csv("./dataset_ensable_predclasses.csv", index=False)
