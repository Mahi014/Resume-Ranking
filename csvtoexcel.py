import pandas as pd

csv_file = 'resume_rankings.csv'
df = pd.read_csv(csv_file)
excel_file = 'output.xlsx'
df.to_excel(excel_file, index=False)

print("Conversion successful!")
