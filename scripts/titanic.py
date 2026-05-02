import os
import pandas as pd
from src.ezneuro import one_hot_encode_column, binary_encode_column

data_path = os.path.abspath(os.path.join("data", "titanic"))
df_train = pd.read_csv(f"{data_path}/train.csv")
# df_gender_submission = pd.read_csv(f"{data_path}/gender_submission.csv")
# df_test = pd.read_csv(f"{data_path}/test.csv")

mydf = one_hot_encode_column(df_train, target_column='Embarked', prefix='Embarked', drop_original=True)
mydf = binary_encode_column(mydf, target_column='Sex', true_value='male', new_column_name='is_male', drop_original=True)
print(mydf.head())