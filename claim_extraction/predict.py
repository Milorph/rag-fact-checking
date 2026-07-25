import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from common.resource_manager import load_resource
model = load_resource("claim_extraction_model.p")
model2 = load_resource("claim_extraction_model2.p")

label_map = {
    0: "Unimportant Factual Statement",
    1: "Check-worthy Factual Statement",
    2: "Non-factual Statement"
}

def func_part1(sentence: str):

    label = int(model2.predict([sentence])[0])

    return {
        "check_worthy": label == 1,
        "label": label,
        "label_name": label_map[label]
    }
    
    
## test

if __name__ == "__main__":

    sentence = "The inflation rate reached 20% last month."
    result = func_part1(sentence)
    print(result)