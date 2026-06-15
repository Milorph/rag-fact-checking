from datasets import load_dataset

mnli = load_dataset("nyu-mll/multi_nli")
anli = load_dataset("facebook/anli")
snli = load_dataset("stanfordnlp/snli")

print(mnli)
print(mnli["train"][0])  #get a single row
print(mnli["validation_matched"][0])  
print(mnli["validation_mismatched"][0]) 

print("-------")

print(anli)
print(anli["train_r1"][0])
print(anli["dev_r1"][0])
print(anli["test_r1"][0])

print("-------")

print(snli)
print(snli["train"][0])
print(snli["validation"][0])
print(snli["test"][0])
