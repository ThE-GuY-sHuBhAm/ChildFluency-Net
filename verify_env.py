python -c "
import pandas as pd
df = pd.read_csv('data/raw/metadata/SEP-28k_labels.csv', nrows=3)
print('COLUMNS:', list(df.columns))
print()
print(df.head(3).to_string())
"