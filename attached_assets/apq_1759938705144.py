import pandas as pd

df = pd.read_csv("data/crop_yield.csv")
pd.set_option('display.max_columns', None)

print(y.describe())
