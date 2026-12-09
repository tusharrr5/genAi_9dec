import pandas as pd
path="/User/depeshsikarwar/Desktop/GenAI/lec03/sample.xlsx"
df=pd.read_excel(path)
print(dir(df))
sheets=pd.read_excel(path,sheet_name=None)
print(sheets.key())