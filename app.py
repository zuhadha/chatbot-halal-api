from flask import Flask, request
from twilio.twiml.messaging_response import MessagingResponse
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForTokenClassification
import torch
import torch.nn.functional as F

# === App & Device Setup ===
app = Flask(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === Load Tokenizer & Models ===
MODEL_NAME = "indobenchmark/indobert-base-p1"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Load KBLI Classifier
classifier_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=12)
classifier_model.load_state_dict(torch.load("./best_model_kbli_classifier.pt", map_location=device))
classifier_model.to(device)
classifier_model.eval()

# Load NER Model
ner_model = AutoModelForTokenClassification.from_pretrained("./ner_model")
ner_model.to(device)
ner_model.eval()

# Mapping Label
id2label = {
    0: "10216", 1: "10330", 2: "10532", 3: "10710", 4: "10740", 5: "10750",
    6: "10772", 7: "10792", 8: "10793", 9: "10794", 10: "11090", 11: "56103"
}
ner_id2label = ner_model.config.id2label

# Temporary memory for fallback
pending_inputs = {}

# === Predict NER ===
# def predict_ner(text):
#     raw_encoding = tokenizer(text, return_tensors="pt", truncation=True, padding=True, return_offsets_mapping=True)
#     encoding = {k: v.to(device) for k, v in raw_encoding.items()}
#     with torch.no_grad():
#         outputs = ner_model(**encoding)
#         preds = torch.argmax(outputs.logits, dim=2)[0].cpu().numpy()
#     tokens = tokenizer.convert_ids_to_tokens(encoding["input_ids"][0])
#     word_ids = raw_encoding.word_ids(batch_index=0)

#     results = []
#     previous_word_idx = None
#     for token, word_idx, pred in zip(tokens, word_ids, preds):
#         if word_idx is None or word_idx == previous_word_idx:
#             continue
#         label = ner_id2label[pred]
#         results.append((token, label))
#         previous_word_idx = word_idx

#     return results


print(type(tokenizer))
print(tokenizer.is_fast)

# def predict_ner(text):
#     encoding = tokenizer(text, return_tensors="pt", truncation=True, padding=True, is_split_into_words=False)
#     inputs = {k: v.to(device) for k, v in encoding.items()}

#     with torch.no_grad():
#         outputs = ner_model(**inputs)
#         preds = torch.argmax(outputs.logits, dim=2)[0].cpu().numpy()

#     tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
#     word_ids = tokenizer(text).word_ids()

#     results = []
#     previous_word_idx = None
#     for token, word_idx, pred in zip(tokens, word_ids, preds):
#         if word_idx is None or word_idx == previous_word_idx:
#             continue
#         label = ner_id2label[pred]
#         results.append((token, label))
#         previous_word_idx = word_idx

#     return results

def predict_ner(text):
    # Tokenisasi dengan offset untuk word_ids, tapi kita akan exclude offset_mapping saat ke model
    raw_encoding = tokenizer(
        text,
        return_offsets_mapping=True,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    # Pisahkan offset_mapping agar tidak ikut masuk ke model
    model_inputs = {
        k: v.to(device)
        for k, v in raw_encoding.items()
        if k != "offset_mapping"
    }

    with torch.no_grad():
        outputs = ner_model(**model_inputs)
        predictions = torch.argmax(outputs.logits, dim=2)[0].cpu().numpy()

    tokens = tokenizer.convert_ids_to_tokens(model_inputs["input_ids"][0])
    word_ids = raw_encoding.word_ids(batch_index=0)

    results = []
    previous_word_idx = None
    current_word = ""
    current_label = None

    for token, word_idx, pred in zip(tokens, word_ids, predictions):
        if word_idx is None:
            continue

        if word_idx != previous_word_idx:
            if current_word:
                results.append((current_word, current_label))
            current_word = token.replace("##", "")
            current_label = ner_id2label[pred]
            previous_word_idx = word_idx
        else:
            current_word += token.replace("##", "")

    if current_word:
        results.append((current_word, current_label))

    return results


# === Extract Entities ===
def extract_entities(ner_results):
    entities = {"PRODUK": [], "BAHAN": [], "PENYAJIAN": []}
    current_label = None
    current_phrase = []

    for token, label in ner_results:
        if label.startswith("B-"):
            if current_label and current_phrase:
                entities[current_label].append(" ".join(current_phrase))
            current_label = label[2:]
            current_phrase = [token]
        elif label.startswith("I-") and current_label:
            current_phrase.append(token)
        else:
            if current_label and current_phrase:
                entities[current_label].append(" ".join(current_phrase))
            current_label = None
            current_phrase = []

    if current_label and current_phrase:
        entities[current_label].append(" ".join(current_phrase))

    return entities

# === KBLI Prediction ===
def predict_kbli(input_text):
    encoding = tokenizer(input_text, return_tensors="pt", truncation=True, padding=True, max_length=128).to(device)
    with torch.no_grad():
        outputs = classifier_model(**encoding)
        probs = F.softmax(outputs.logits, dim=1)
        confidence, pred_idx = torch.max(probs, dim=1)
        return id2label[pred_idx.item()], confidence.item()

# === WhatsApp Webhook ===
@app.route("/webhook", methods=["POST"])
def whatsapp_webhook():
    sender = request.values.get("From")
    message = request.values.get("Body", "").strip()

    resp = MessagingResponse()
    msg = resp.message()

    ner_output = predict_ner(message)
    entities = extract_entities(ner_output)

    products = entities.get("PRODUK", [])[:3]
    bahan = entities.get("BAHAN", [])
    penyajian = entities.get("PENYAJIAN", [])

    responses = []

    if not products:
        responses.append("Maaf, saya tidak mengenali produk dari pertanyaanmu.")
    else:
        for i, produk in enumerate(products):
            input_text = produk
            if bahan:
                input_text += f" {', '.join(bahan)}"
            if penyajian:
                input_text += f" {', '.join(penyajian)}"

            kbli, confidence = predict_kbli(input_text)

            if confidence < 0.7:
                if produk not in pending_inputs:
                    pending_inputs[sender] = produk
                responses.append(
                    f"🔎 Saya mendeteksi produk *{produk}*, namun belum yakin dengan KBLI-nya.\n"
                    "Untuk saat ini, mohon informasikan bahan dasar atau bentuk penyajian produk tersebut.\n"
                    "Sebagai referensi lengkap, Anda bisa cek: https://cmsbl.halal.go.id/uploads/Kepkaban_No_22_Tahun_2023_Perubahan_150_Juknis_Pendamping_PPH_Self_Declare_f8e6d3990b.pdf"
                )
            else:
                responses.append(f"✅ Produk: *{produk}*\n📑 KBLI: *{kbli}* (confidence {confidence:.2f})")

    # Check if this is follow-up message for bahan/penyajian
    if sender in pending_inputs and not products:
        produk = pending_inputs.pop(sender)
        input_text = produk + " " + message
        kbli, confidence = predict_kbli(input_text)
        if confidence < 0.7:
            responses.append(
                f"⚠️ Setelah mempertimbangkan tambahan info, saya masih belum yakin tentang KBLI-nya.\n"
                "Silakan cek dokumen resmi di atas atau hubungi pendamping halal."
            )
        else:
            responses.append(f"✅ Produk: *{produk}*\n📑 KBLI: *{kbli}* (confidence {confidence:.2f})")

    msg.body("\n\n".join(responses))
    return str(resp)

if __name__ == "__main__":
    app.run(port=5001)
