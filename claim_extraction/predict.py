import joblib

model = joblib.load("model/logistic_regression_balanced.pkl")

label_map = {
    0: "Unimportant Factual Statement",
    1: "Check-worthy Factual Statement",
    2: "Non-factual Statement"
}

def extract_claim(sentence):

    label = int(model.predict([sentence])[0])

    ## 1: checkworthy factual
    if label != 1: 
        return None

    return {
        "claim": sentence,
        "label": 1
    }
    