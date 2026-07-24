import main
from common import dataset

_, validation, _ = dataset.classify_evidence_with_answer()
print(f"validation size: {len(validation)}")

import pandas as pd

dt = pd.DataFrame({
    'input': pd.Series(dtype='str'),
    'answer': pd.Series(dtype='str')
})

for val in validation:
    for output in val['output']:
        dt.loc[len(dt)] = [val['input'], output['answer']]

print(dt.head())

N = 5  # how many *successful* claims to collect, go back to 1 if you want faster time
found = 0
i = 0
while found < N and i < len(dt):
    row = dt.iloc[i]
    print(f"\nExample: {i}")
    print(f"Real answer: {row['answer']}")
    try:
        ok = main.pipeline(query=row['input'], k=5)
        if ok:
            found += 1
        else:
            print(f"Example {i} skipped, trying next one")
    except Exception as e:
        print(f"Example {i} failed: {e}, trying next one")
    i += 1

