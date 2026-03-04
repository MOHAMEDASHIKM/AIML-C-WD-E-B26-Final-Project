import re
import torch
from datasets import load_dataset
from sklearn.preprocessing import LabelEncoder
from transformers import AutoTokenizer

MAX_LEN = 64
MAX_SAMPLES = 8000
TOKENIZER_NAME = "distilbert-base-uncased"

def clean_text(text):
    if text is None:
        return ""
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text

def load_and_preprocess():
    dataset = load_dataset("Tobi-Bueck/customer-support-tickets")
    data = dataset['train']

    filtered = [
        (clean_text(body), queue)
        for body, queue in zip(data['body'], data['queue'])
        if body is not None and queue is not None
    ]

    filtered = filtered[:MAX_SAMPLES]

    texts = [x[0] for x in filtered]
    labels = [x[1] for x in filtered]

    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    encodings = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt"
    )

    input_ids = encodings["input_ids"]
    labels_tensor = torch.tensor(encoded_labels)

    return input_ids, labels_tensor, label_encoder