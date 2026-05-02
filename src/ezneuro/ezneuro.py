import os
import pandas as pd

def one_hot_encode_column(df, target_column, prefix, drop_original=True):
    """
    Performs one-hot encoding on a specific column of a DataFrame.
    
    Args:
        df (pd.DataFrame): The source DataFrame.
        target_column (str): The name of the column containing the enums.
        prefix (str): Prefix for the newly created columns.
        drop_original (bool): Whether to remove the original column after transformation.
        
    Returns:
        pd.DataFrame: A new DataFrame with the dummy variables.
    
    Example usage:
    data = {'id': [101, 102, 103], 'type': ['A', 'B', 'C']}
    df = pd.DataFrame(data)

    df_result = one_hot_encode_column(df, target_column='type', prefix='type', drop_original=True)
    print(df_result)
    """
    # Create the dummy columns (One-Hot Encoding)
    dummies = pd.get_dummies(df[target_column], prefix=prefix)
    
    # Concatenate with the original DataFrame (excluding the target column if drop_original is True)
    if drop_original:
        df_encoded = pd.concat([df.drop(columns=[target_column]), dummies], axis=1)
    else:
        df_encoded = pd.concat([df, dummies], axis=1)
    
    return df_encoded

def binary_encode_column(df, target_column, true_value=None, new_column_name=None, drop_original=True):
    """
    Converts a categorical column with two values into a single boolean (0/1) column.
    
    Args:
        df (pd.DataFrame): The source DataFrame.
        target_column (str): Column to be transformed.
        true_value (str, optional): The specific string that should represent 1. 
                                     If None, the first value encountered is used.
        new_column_name (str, optional): Name of the resulting column. 
                                         Defaults to 'is_{true_value}'.
        drop_original (bool): Whether to remove the source column.

    Returns:
        pd.DataFrame: DataFrame with the new binary column.
    """
    # 1. Determine which value represents 1 (True)
    if true_value is None:
        true_value = df[target_column].unique()[0]
    
    # 2. Set the name of the new column
    if new_column_name is None:
        new_column_name = f"is_{true_value.lower()}"
    
    # 3. Create the boolean mapping (1 if matches true_value, else 0)
    df_result = df.copy()
    df_result[new_column_name] = (df_result[target_column] == true_value).astype(int)
    
    # 4. Cleanup
    if drop_original:
        df_result = df_result.drop(columns=[target_column])
        
    return df_result


