
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import numpy as np
import os
from sklearn.feature_selection import SelectFromModel
from csv import writer
from evaluation import frameFolds, reportMetrics


'''
Random Forest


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



report_location = "featureselection_1d.csv"
if os.path.isfile(report_location):
    os.remove(report_location)
# NOTE we do not need to scale the features as we are using a decision based algorithm


dataset = pd.read_csv("./dataset_report_notebook.csv")


meta_headers = ['Cropped Frame','Original Frame', "HOG","Laplace of Gaussian","Gabor Wavelet","Centroid_x","Centroid_y"]

frames = dataset['Original Frame']
meta_data = dataset.filter(meta_headers, axis=1)
dataset.drop(meta_headers, axis=1, inplace=True)

# SIFT finds a different number of points in every nucleus, so its columns do not
# line up between nuclei. The ensemble leaves them out as well.
SIFT = dataset.filter(regex=("SIFT.*"))
dataset.drop(SIFT, axis=1, inplace=True)

dataset= dataset.replace("Healthy",1)
dataset = dataset.replace("Damaged",0)

dataset = dataset.fillna(0)


# 0 = Damaged, 1 = Healthy
y = dataset['True Classification'].astype(int).to_numpy()
dataset.drop(labels=['True Classification'], axis=1,inplace = True)

head = np.array(dataset.columns.values)

X = dataset.to_numpy(dtype=float)

max_features = min(X.shape[1],X.shape[0])

# Every prediction is stored at the row it belongs to
y_pred = np.empty(len(y), dtype=int)

for train, test in frameFolds(frames):
    regressor = RandomForestClassifier(n_estimators=100, random_state=2, max_depth=10, criterion='gini', max_features=max_features)
    regressor.fit(X[train], y[train])
    y_pred[test] = regressor.predict(X[test])

reportMetrics(y, y_pred)
