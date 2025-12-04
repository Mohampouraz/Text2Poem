import os
import pickle
import threading
import torch
import torch.nn as nn
import numpy as np
import re
from flask import Flask
from telegram import Update
from telegram.constants import ParseMode
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes
from openai import OpenAI

class SemanticPoemModel(nn.Module):
    def __init__(self, num_classes, vocab_size, embed_dim, cnn_filters, lstm_hidden):
        super(SemanticPoemModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(0.4)
        self.cnn = nn.Conv1d(embed_dim, cnn_filters, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(cnn_filters, lstm_hidden, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(lstm_hidden * 2, num_classes)

    def forward_features(self, x):
        b, seq_len, words = x.size()
        x = x.view(b * seq_len, words) 
        x = self.embedding(x)
        x = x.permute(0, 2, 1)
        x = self.cnn(x)
        x = self.relu(x)
        x, _ = torch.max(x, dim=2)
        x = x.view(b, seq_len, -1)
        x = self.dropout(x)
        lstm_out, _ = self.lstm(x)
        doc_embedding = torch.mean(lstm_out, dim=1)
        return doc_embedding

class DeploymentSearchEngine:
    def __init__(self, model, vocab, config, device):
        self.model = model
        self.vocab = vocab
        self.config = config
        self.device = device
        self.embeddings = None
        self.metadata = []

    def clean_and_split(self, text):
        hemistichs = str(text).split('\n')
        cleaned = []
        for h in hemistichs:
            tokens = re.findall(r'\w+', h)
            if len(tokens) > 0:
                cleaned.append(tokens[:self.config['max_words']])
        return cleaned

    def text_to_tensor_dynamic(self, lines_list_of_lists):
        n = len(lines_list_of_lists)
        matrix = np.zeros((n, self.config['max_words']), dtype=int)
        for i, words in enumerate(lines_list_of_lists):
            for j, word in enumerate(words):
                if j >= self.config['max_words']: break
                matrix[i, j] = self.vocab.get(word, self.vocab["<UNK>"])
        return torch.tensor(matrix, dtype=torch.long).unsqueeze(0)

    def search(self, query_text, top_k=3):
        clean_q = self.clean_and_split(query_text)
        if not clean_q: return []
        t_in = self.text_to_tensor_dynamic(clean_q).to(self.device)
        self.model.eval()
        with torch.no_grad():
            q_emb = self.model.forward_features(t_in)
            q_emb = torch.nn.functional.normalize(q_emb, p=2, dim=1)
        sims = torch.mm(q_emb, self.embeddings.t())
        scores, idxs = torch.topk(sims, k=50)
        
        grouped = {}
        for score, idx in zip(scores[0], idxs[0]):
            meta = self.metadata[idx.item()]
            key = meta['full_text']
            if key not in grouped:
                grouped[key] = {'poet': meta['poet'], 'full_text': meta['full_text'], 'max_score': score.item()}
            if score.item() > grouped[key]['max_score']:
                grouped[key]['max_score'] = score.item()
        
        final = list(grouped.values())
        final.sort(key=lambda x: x['max_score'], reverse=True)
        return final[:top_k]

print("⏳ Loading System...")
DEVICE = torch.device('cpu') # Render Free Tier only supports CPU

try:
    with open('artifacts.pkl', 'rb') as f: artifacts = pickle.load(f)
    VOCAB = artifacts['vocab']
    CONFIG = artifacts['config']
    
    model = SemanticPoemModel(len(artifacts['le_classes']), len(VOCAB), CONFIG['embedding_dim'], CONFIG['cnn_filters'], CONFIG['lstm_hidden']).to(DEVICE)
    model.load_state_dict(torch.load('best_poem_model.pth', map_location=DEVICE))
    
    engine = DeploymentSearchEngine(model, VOCAB, CONFIG, DEVICE)
    engine.embeddings = torch.load('poem_embeddings.pt', map_location=DEVICE)
    with open('poem_metadata.pkl', 'rb') as f: engine.metadata = pickle.load(f)
    
    print("✅ System Loaded Successfully.")
except Exception as e:
    print(f"❌ Critical Error Loading Files: {e}")
    engine = None

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

def rag_response(query):
    if not engine: return "خطا: سیستم لود نشده است."
    
    # 1. جستجو
    results = engine.search(query, top_k=3)
    if not results: return "شعری مرتبط پیدا نشد."
    
    # 2. کانتکست
    context = "\n".join([f"- {r['full_text']} ({r['poet']})" for r in results])
    
    # 3. GPT
    try:
        completion = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "تو یک ادیب هستی. بر اساس اشعار زیر به سوال کاربر پاسخ تحلیلی بده."},
                {"role": "user", "content": f"سوال: {query}\n\nاشعار:\n{context}"}
            ]
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"نتایج پیدا شد ولی هوش مصنوعی پاسخ نداد.\n\nشعر مرتبط:\n{results[0]['full_text']}"


async def handle_msg(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await context.bot.send_chat_action(update.effective_chat.id, 'typing')
    ans = rag_response(update.message.text)
    await update.message.reply_text(ans)

app = Flask(__name__)
@app.route('/')
def health(): return "OK", 200

if __name__ == "__main__":
    # اجرای فلاسک
    threading.Thread(target=lambda: app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))).start()
    
    # اجرای تلگرام
    TOKEN = os.environ.get("TELEGRAM_TOKEN")
    if TOKEN:
        bot = ApplicationBuilder().token(TOKEN).build()
        bot.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_msg))
        bot.run_polling()
