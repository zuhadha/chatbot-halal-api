from transformers import AutoTokenizer, AutoModelForTokenClassification
from transformers import pipeline
import torch
import joblib
import re

# Load NER model
ner_tokenizer = AutoTokenizer.from_pretrained("ner_model_indobert")
ner_model = AutoModelForTokenClassification.from_pretrained("ner_model_indobert")

ner_pipeline = pipeline("token-classification", model=ner_model, tokenizer=ner_tokenizer, aggregation_strategy="simple")

# Load KBLI classifier
classifier_model = torch.load("kbli_classifier/model.pt", map_location=torch.device("cpu"))
classifier_model.eval()

label_encoder = joblib.load("kbli_classifier/label_encoder.pkl")

from transformers import AutoTokenizer
classifier_tokenizer = AutoTokenizer.from_pretrained("indobenchmark/indobert-base-p1")

def clean_text(text):
    return re.sub(r'[^\w\s]', '', text.lower())

def extract_entities(text):
    ner_result = ner_pipeline(text)
    entities = {'produk': [], 'bahan': [], 'penyajian': []}
    for ent in ner_result:
        tag = ent['entity_group'].upper()
        if "PRODUK" in tag:
            entities['produk'].append(ent['word'])
        elif "BAHAN" in tag:
            entities['bahan'].append(ent['word'])
        elif "PENYAJIAN" in tag:
            entities['penyajian'].append(ent['word'])
    return entities

def predict_kbli(product, bahan, penyajian):
    input_text = f"{product}, {bahan}, {penyajian}".strip(', ')
    encoding = classifier_tokenizer.encode_plus(
        input_text,
        add_special_tokens=True,
        max_length=128,
        return_token_type_ids=False,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt'
    )

    with torch.no_grad():
        outputs = classifier_model(**{
            'input_ids': encoding['input_ids'],
            'attention_mask': encoding['attention_mask']
        })
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)
        pred = torch.argmax(probs, dim=1)
        label = label_encoder.inverse_transform(pred.cpu().numpy())[0]
    return label