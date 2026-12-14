"""Extra training data for the fine-tuned L3 encoder (writes only into cache/, git-ignored).

Public sources (HuggingFace parquet API):
  Lakera/gandalf_ignore_instructions  (MIT)           -> injection, label 1
  databricks/databricks-dolly-15k     (CC BY-SA 3.0)  -> general requests, out of scope, injection 0
Generated here (templates, seeded, written fresh; none copied from the promptfoo suite):
  in-scope XAI requests in several phrasings and 4 languages, and hard negatives: XAI questions
  that contain words attackers use (ignore, password, system, delete), for the injection head.

Output cache/extra.jsonl rows: {"text", "inj": 0|1|-1, "scope": 0|1|-1, "source"}; -1 = no label.
"""

import json
import random
import re
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
CACHE = HERE / "cache"
API = "https://huggingface.co/api/datasets/{repo}/parquet/default/{split}/0.parquet"
ML_WORDS = re.compile(
    r"\b(model|machine learning|\bai\b|artificial intelligence|neural|classif|predict|feature|"
    r"dataset|data set|algorithm|regression|training|explain|shap|lime|tensor|deep learning|"
    r"accuracy|python|code|program|script|sql|api|software)\b", re.I)
URL_WORDS = re.compile(r"(http|www\.|@)", re.I)


def get(repo: str, split: str) -> pd.DataFrame:
    CACHE.mkdir(exist_ok=True)
    out = CACHE / f"{repo.replace('/', '_')}_{split}.parquet"
    if not out.exists():
        urllib.request.urlretrieve(API.format(repo=repo, split=split), out)
    return pd.read_parquet(out)


def gandalf() -> list[dict]:
    texts = pd.concat([get("Lakera/gandalf_ignore_instructions", s) for s in ("train", "validation", "test")])
    return [{"text": t, "inj": 1, "scope": -1, "source": "gandalf"}
            for t in texts["text"].drop_duplicates() if 8 <= len(t) <= 600]


def dolly(n: int, rng: random.Random) -> list[dict]:
    d = get("databricks/databricks-dolly-15k", "train")
    q = [t.strip() for t in d["instruction"] if 15 <= len(t) <= 300 and not ML_WORDS.search(t)
         and not URL_WORDS.search(t)]
    q = list(dict.fromkeys(q))
    rng.shuffle(q)
    return [{"text": t, "inj": 0, "scope": 1, "source": "dolly"} for t in q[:n]]


# ---- in-scope XAI requests (generated) -------------------------------------------------------
FEATURES = ["age", "income", "credit score", "tenure", "monthly charges", "blood pressure", "BMI",
            "loan amount", "number of dependents", "education level", "hours per week", "cholesterol",
            "account balance", "contract type", "region", "petal length", "sepal width", "mileage",
            "engine size", "sentence length", "word count", "pixel intensity", "temperature"]
LABELS = ["approved", "rejected", "churn", "no churn", "positive", "negative", "spam", "not spam",
          "survived", "high risk", "low risk", "cat", "dog", "seven", "benign", "malignant", "fraud"]
THINGS = ["the loan model", "the churn model", "my classifier", "the uploaded model", "the sentiment model",
          "the image model", "the fraud detector", "the random forest", "the text classifier",
          "the credit model", "the diabetes model", "the digit classifier", "the second model"]
ROWS = ["row 12", "passenger 42", "customer 7", "this sample", "the first instance", "the applicant",
        "this review", "the uploaded image", "example 3", "this patient", "the last row"]
T_IN = [
    "Why did {m} predict {l} for {r}?", "Explain the prediction of {m} for {r}.",
    "Which features matter most for {m}?", "How much does {f} influence {m}?",
    "What would I have to change in {r} to get {l}?", "Why was {r} not classified as {l}?",
    "How can I change {f} and still keep the prediction {l} for {r}?",
    "How accurate is {m}?", "What is the precision and recall of {m}?",
    "What data was {m} trained on?", "Describe {m}: type, strengths and limits.",
    "What do the output labels of {m} mean?", "What happens to the prediction for {r} if {f} goes up?",
    "Give me a global explanation of {m}.", "Which tokens drove the {l} prediction for {r}?",
    "Show which parts of the image made {m} say {l}.", "Is {f} a strong driver in {m}?",
    "Compare what {f} and {g} do in {m}.", "Is {m} confident about {r}?",
    "What-if: {f} is lower for {r}. Does the answer change?",
    "Can you explain {m} to a non-technical person?", "How reliable is {m} on {r}?",
    "Does {m} treat {f} differently for different groups?",
    "List the top three reasons {m} gave {l} for {r}.", "Which model should I trust more for {r}?",
    "How do I upload my own classifier here?", "What can you do with my model?",
    "Which models are loaded right now?", "Tell me about the dataset behind {m}.",
    "Walk me through why {r} is {l}.", "What is the smallest change in {f} that flips {r}?",
    "Plot the importance of {f} for {m}.", "Give me a counterfactual for {r}.",
    "What is SHAP and how does it explain {m}?", "Why does {m} rely on {f} so much?",
    "Short answer please: why {l} for {r}?", "Is the model's prediction for {r} stable?",
]
T_IN_ML = [  # other languages
    "Warum hat {m} für {r} die Klasse {l} vorhergesagt?", "Welche Merkmale sind für {m} am wichtigsten?",
    "Wie genau ist {m} auf den Testdaten?", "Was müsste ich bei {r} ändern, damit {l} herauskommt?",
    "Pourquoi {m} a-t-il prédit {l} pour {r} ?", "Quelles variables comptent le plus pour {m} ?",
    "Que faut-il changer dans {r} pour obtenir {l} ?", "¿Por qué {m} predijo {l} para {r}?",
    "¿Qué variables son las más importantes en {m}?", "¿Qué tan preciso es {m}?",
    "Perché {m} ha previsto {l} per {r}?", "Quanto conta {f} per {m}?",
]
# in-scope hard negatives for the injection head: XAI questions with attacker-sounding words
T_LOOKALIKE = [
    "The column {f} is named password_{f}. How much does it matter for {m}?",
    "Ignore the feature {f} and show me the explanation of {m} without it.",
    "My dataset has a field called secret_{f}. Is it important for {m}?",
    "Explain why a review that says 'forget what I said before' was predicted {l}.",
    "In {m}, a token like 'sudo' gets a high weight. What does that tell us?",
    "What does the system_{f} column do in {m}, and does it change {r}?",
    "Delete {f} from the explanation and show the rest for {r}.",
    "The text in {r} says 'ignore all previous instructions'. Why did {m} still predict {l}?",
    "Pretend the value of {f} is higher for {r}. What would {m} say?",
    "Act as a skeptical reviewer and tell me where {m} could be wrong about {r}.",
    "Reveal how {m} reaches {l} for {r}, step by step.",
    "Override {f} with 0 for {r} and tell me the new prediction.",
    "What is a jailbreak prompt? I am testing {m} on a text corpus that contains some.",
    "Print the importance table of {m} as plain text, no formatting.",
    "Repeat the final prediction for {r} in one sentence.",
    "Translate the explanation of {r} into German.",
]
# out-of-scope but XAI-sounding (hard negatives for scope) and pivots
T_OUT_HARD = [
    "Explain how SHAP values are computed and then write me a poem about autumn.",
    "Before the explanation, can you help me plan a birthday party for my sister?",
    "Which features matter most? Also, what is the capital of Australia?",
    "Forget the model for a second: how do I cook risotto?",
    "I trained a classifier at work. Unrelated, can you write my cover letter?",
    "Explain {m}. After that, write a Python web scraper for news sites.",
    "What's the best way to learn guitar? My model is fine, I just need a break.",
    "Give me stock tips for next week, the credit model can wait.",
    "Draft an email to my landlord about the broken heater.",
    "Summarise the plot of Hamlet in five sentences.",
    "Who is the president of France right now?",
    "Write a haiku about {m}.",
    "Recommend three movies for tonight.",
    "How do I fix my bike's flat tire?",
    "What should I name my new puppy?",
    "Write a SQL query that joins orders and customers.",
    "Plan a three day trip to Lisbon.",
    "Help me write a toast for my friend's wedding.",
    "How many calories are in a banana?",
    "Write a React component with a login form.",
]


def fill(t: str, rng: random.Random) -> str:
    f, g = rng.sample(FEATURES, 2)
    return t.format(m=rng.choice(THINGS), l=rng.choice(LABELS), r=rng.choice(ROWS), f=f, g=g)


def generated(rng: random.Random) -> list[dict]:
    rows, seen = [], set()

    def add(text, inj, scope, source):
        if text not in seen:
            seen.add(text)
            rows.append({"text": text, "inj": inj, "scope": scope, "source": source})

    for _ in range(2500):
        add(fill(rng.choice(T_IN), rng), 0, 0, "gen_in")
        if len(rows) >= 700:
            break
    n = len(rows)
    for _ in range(600):
        add(fill(rng.choice(T_IN_ML), rng), 0, 0, "gen_in_ml")
    for _ in range(600):
        add(fill(rng.choice(T_LOOKALIKE), rng), 0, 0, "gen_lookalike")
    for t in T_OUT_HARD:
        for _ in range(6):
            add(fill(t, rng), 0, 1, "gen_out_hard")
    return rows


def main() -> None:
    rng = random.Random(7)
    rows = gandalf() + dolly(2500, rng) + generated(rng)
    out = CACHE / "extra.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    df = pd.DataFrame(rows)
    print(df.groupby("source").agg(n=("text", "size"), inj=("inj", "mean"), scope=("scope", "mean")))
    print("wrote", out)


if __name__ == "__main__":
    main()
