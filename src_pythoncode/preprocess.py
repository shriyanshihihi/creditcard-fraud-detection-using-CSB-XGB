import pandas as pd
from sklearn.model_selection import train_test_split

def load_data(path='../data/creditcard.csv'):
    return pd.read_csv(path)

def split_data(df):
    X = df.drop("Class", axis=1)
    y = df["Class"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
