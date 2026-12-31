import os
import gradio as gr
import numpy as np
from google import genai
from pypdf import PdfReader

api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise ValueError("Lütfen GEMINI_API_KEY ortam değişkenini tanımlayın.")

client = genai.Client(api_key=api_key)

aktif_chunks = []
aktif_vektorler = []


def embedding_al(metin):
    res = client.models.embed_content(
        model="gemini-embedding-001",
        contents=metin,
    )
    return np.array(res.embeddings[0].values, dtype=float)


def kosinus_benzerligi(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def pdf_ara(soru, chunks, vektorler, adet=2, esik=0.60):
    soru_vektoru = embedding_al(soru)
    skorlar = []
    for chunk, vec in zip(chunks, vektorler):
        skor = kosinus_benzerligi(soru_vektoru, vec)
        if skor >= esik:
            skorlar.append((skor, chunk))
    skorlar.sort(key=lambda x: x[0], reverse=True)
    return skorlar[:adet]


def pdf_isle(dosya):
    global aktif_chunks, aktif_vektorler
    if dosya is None:
        return "Henüz dosya seçilmedi."

    reader = PdfReader(dosya.name)
    yeni_chunks = []
    for sayfa_no, sayfa in enumerate(reader.pages, 1):
        yazi = (sayfa.extract_text() or "").strip()
        paragraflar = [p.strip() for p in yazi.split("\n\n") if len(p.strip()) > 20]
        for p in paragraflar:
            yeni_chunks.append({"sayfa": sayfa_no, "metin": p})

    if not yeni_chunks:
        return "Bu PDF'ten metin okunamadı."

    aktif_chunks = yeni_chunks
    aktif_vektorler = [embedding_al(c["metin"]) for c in yeni_chunks]
    return f"Hazır! {len(reader.pages)} sayfa, {len(yeni_chunks)} parça indekslendi."


def cevapla(soru, gecmis, esik):
    if not soru.strip():
        return "", gecmis
    if not aktif_chunks:
        yanit = "Önce bir PDF yükleyip indeksleyin."
    else:
        sonuclar = pdf_ara(soru, aktif_chunks, aktif_vektorler, adet=2, esik=esik)
        if not sonuclar:
            yanit = "Bu dokümanda ilgili bilgi bulunamadı (benzerlik eşiği altında)."
        else:
            baglam = "\n\n".join(f"[Sayfa {c['sayfa']}]\n{c['metin']}" for _, c in sonuclar)
            prompt = f"""Sen bir teknik doküman asistanısın.
Sadece aşağıdaki kaynaklara dayanarak Türkçe, kısa ve net cevap ver.
Cevabın sonunda mutlaka kaynak sayfa numarasını parantez içinde yaz (örnek: (Sayfa 2)).
Kaynaklarda net cevap yoksa 'Bu dokümanda bu bilgi yok.' de.

KAYNAKLAR:
{baglam}

SORU:
{soru}
"""
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
            )
            kaynak_ozeti = " | ".join(f"Sayfa {c['sayfa']} ({skor:.2f})" for skor, c in sonuclar)
            yanit = f"{response.text}\n\n*Kaynaklar: {kaynak_ozeti}*"

    gecmis.append({"role": "user", "content": soru})
    gecmis.append({"role": "assistant", "content": yanit})
    return "", gecmis


with gr.Blocks(title="PDF RAG Asistanı") as demo:
    gr.Markdown("## PDF RAG Asistanı (Gemini + Embeddings)")
    with gr.Row():
        pdf_input = gr.File(label="PDF Yükle", file_types=[".pdf"])
        durum = gr.Textbox(label="Durum", value="Lütfen bir PDF yükleyin.", interactive=False)
    esik_slider = gr.Slider(minimum=0.40, maximum=0.85, value=0.60, step=0.05, label="Benzerlik Eşiği")
    yukle_btn = gr.Button("PDF'i İndeksle")
    yukle_btn.click(pdf_isle, inputs=pdf_input, outputs=durum)

    chatbot = gr.Chatbot(height=350)
    soru_kutusu = gr.Textbox(placeholder="Sorunu yazıp Enter'a bas...", label="Soru")
    soru_kutusu.submit(cevapla, inputs=[soru_kutusu, chatbot, esik_slider], outputs=[soru_kutusu, chatbot])

if __name__ == "__main__":
    demo.launch()
