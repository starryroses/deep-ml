import pandas as pd


def first_look(df):
    summary = pd.DataFrame({
        "column": df.columns.tolist(),
        "dtype": [str(dtype) for dtype in df.dtypes],
        "missing": df.isna().sum().tolist(),
        "unique": [df[col].nunique(dropna=True) for col in df.columns],
    })
    return df.shape, summary
