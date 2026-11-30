import sklearn
from sklearn import preprocessing, metrics
from sklearn import linear_model, kernel_ridge, svm, ensemble, neighbors
import pandas as pd
import numpy as np
import os

import featurizations




# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
def __main__():
    data_path = os.path.abspath("/scratch/leebrian/elton/Machine-Learning-Energetic-Molecules-Notebooks/datasets/")
    df = pd.read_csv(os.path.join(data_path, "repfeat-Huang_Massa_data_with_all_SMILES_CDS_ES_SoB.csv"))

    print(df)

if __name__ == "__main__":
    __main__()