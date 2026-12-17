import ast
import torch

from modules.data_loader import load_and_filter
from modules.train_transformer import load_best_model, create_tokenizer, align_predictions_back_to_words
from modules.transformer_data import demonstrate_alignment

train, val, test = load_and_filter()

LABEL_LIST = ['I-SENTIMENT', 'O', 'I-ASPECT', 'B-SENTIMENT', 'B-ASPECT']
ID2LABEL = {i: label for i, label in enumerate(LABEL_LIST)}
tokens_test = ast.literal_eval(train["tokens"][1])
labels_test = ast.literal_eval(train["seq_label"][1])
labels_test = [ID2LABEL[l] for l in labels_test]

model = load_best_model()
model_dir = model.config._name_or_path if hasattr(model.config, "_name_or_path") else "EXPERIMENTS/transformer_best_model"
tokenizer = create_tokenizer(model_dir)

LABEL_LIST = ['I-SENTIMENT', 'O', 'I-ASPECT', 'B-SENTIMENT', 'B-ASPECT']
ID2LABEL = {i: label for i, label in enumerate(LABEL_LIST)}
# tokens_test = ast.literal_eval(train["tokens"][1])
# labels_test = ast.literal_eval(train["seq_label"][1])

tokens_test = ["mankjubkan", "idiot", "anjing", "miskin"]
labels_test = [0, 0, 0, 1]

demonstrate_alignment(tokens_test, labels_test)

string_example = "Ramahnya pelayan patut diacungi jempol."

tokens_test = string_example.split()
labels_pred_example = []
detail_per_word = []   # simpan subwords, word_ids, subword_preds per kata

with torch.no_grad():
    for token in tokens_test:
        encoded = tokenizer(
            [token],                      # ✅ list, bukan string
            is_split_into_words=True,
            truncation=True,
            return_tensors="pt",
        )
        word_ids       = encoded.word_ids()
        input_ids      = encoded["input_ids"].to("cpu")
        attention_mask = encoded["attention_mask"].to("cpu")

        outputs        = model(input_ids=input_ids, attention_mask=attention_mask)
        subword_preds  = outputs.logits.argmax(dim=-1)[0].cpu().tolist()

        word_preds = align_predictions_back_to_words(word_ids, subword_preds, ID2LABEL)
        labels_pred_example.append(word_preds)

        subwords = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0])
        detail_per_word.append({
            "token":         token,
            "subwords":      subwords,
            "word_ids":      word_ids,
            "subword_preds": subword_preds,
        })

# ===== Tampilan sama seperti fungsi demo, TAPI subword prediction ikut tampil =====
print("\n--- Subword Predictions → Word-Level Alignment ---")
print(f"{'Subword':<20} | {'Word ID':<8} | {'Subword Pred':<15} | {'Action'}")
print("-" * 72)

for info in detail_per_word:
    previous_word_idx = None
    for sw, w_idx, pred_id in zip(info["subwords"], info["word_ids"], info["subword_preds"]):
        pred_label = ID2LABEL.get(pred_id, f"UNKNOWN({pred_id})")
        if w_idx is None:
            action = "Skipped (special token)"
        elif w_idx != previous_word_idx:
            action = f"Kept → word[{w_idx}]"
            previous_word_idx = w_idx
        else:
            action = "Skipped (continuation subword)"
        print(f"{sw:<20} | {str(w_idx):<8} | {pred_label:<15} | {action}")

print("\n--- Reconstructed Word-Level Predictions ---")
for tok, pred in zip(tokens_test, labels_pred_example):
    p = pred[0] if isinstance(pred, list) and pred else pred
    print(f"  {tok!r:<20} → {p}")