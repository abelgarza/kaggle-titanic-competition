import os
import pandas as pd

data_path = os.path.abspath(os.path.join("data", "titanic"))
df_gender_submission = pd.read_csv(f"{data_path}/gender_submission.csv")
df_test = pd.read_csv(f"{data_path}/test.csv")
df_train = pd.read_csv(f"{data_path}/train.csv")

