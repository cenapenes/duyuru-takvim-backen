import io
import json
import os
from datetime import date, datetime

import cv2
import numpy as np
import pytesseract
from dotenv import load_dotenv
from flask import Flask, jsonify, request
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader

load_dotenv()

app = Flask(__name__)
CORS(app)

# PostgreSQL (Neon) bağlantısı + uyku modu kopma koruması
app.config["SQLALCHEMY_DATABASE_URI"] = os.getenv("DATABASE_URL")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
    "pool_pre_ping": True,
    "pool_recycle": 300,
}
db = SQLAlchemy(app)


# --- VERİTABANI TABLOLARI ---
class User(db.Model):
    __tablename__ = "users"
    id = db.Column(db.Integer, primary_key=True)
    ad_soyad = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    sifre_hash = db.Column(db.String(255), nullable=False)


class Event(db.Model):
    __tablename__ = "events"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    baslik = db.Column(db.String(200), nullable=False)
    tarih = db.Column(db.String(20), nullable=False)
    saat = db.Column(db.String(50), default="")
    konum = db.Column(db.String(200), default="")
    aciklama = db.Column(db.Text, default="")

    def to_dict(self):
        return {
            "id": self.id,
            "baslik": self.baslik,
            "tarih": self.tarih,
            "saat": self.saat,
            "konum": self.konum,
            "aciklama": self.aciklama,
        }


# --- YAPAY ZEKÂ JSON ŞEMASI ---
class EtkinlikBilgisi(BaseModel):
    baslik: str = Field(description="Etkinliğin veya sınavın kısa adı (yazım hataları düzeltilmiş)")
    tarih: str = Field(description="YYYY-AA-GG formatında tarih. Bulunamazsa boş bırak")
    saat: str = Field(description="SS:DD - SS:DD veya SS:DD formatında saat. Bulunamazsa boş bırak")
    konum: str = Field(description="Salon, fakülte, derslik veya konum bilgisi. Bulunamazsa boş bırak")
    aciklama: str = Field(description="Etkinlik hakkında 1 cümlelik kısa özet")


gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

with app.app_context():
    db.create_all()


def tarih_duzenle(ham_tarih: str):
    temiz = ham_tarih.strip()
    formatlar = ("%Y-%m-%d", "%Y%m%d", "%d.%m.%Y", "%d/%m/%Y", "%d-%m-%Y")
    for fmt in formatlar:
        try:
            return datetime.strptime(temiz, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


# --- REST API UÇ NOKTALARI ---
@app.route("/", methods=["GET"])
def health_check():
    return jsonify({"durum": "calisiyor", "servis": "Duyuru Takvim API"}), 200


@app.route("/api/analyze", methods=["POST"])
def analyze_file():
    if "file" not in request.files:
        return jsonify({"hata": "Lütfen 'file' alanında bir görsel veya PDF gönderin."}), 400

    dosya = request.files["file"]
    dosya_adi = dosya.filename.lower()
    dosya_baytlari = dosya.read()

    if dosya_adi.endswith(".pdf"):
        okuyucu = PdfReader(io.BytesIO(dosya_baytlari))
        ham_metin = "\n".join((sayfa.extract_text() or "") for sayfa in okuyucu.pages)
    else:
        veri = np.frombuffer(dosya_baytlari, np.uint8)
        goruntu = cv2.imdecode(veri, cv2.IMREAD_COLOR)
        if goruntu is None:
            return jsonify({"hata": "Görsel okunamadı."}), 400

        # OpenCV ön işleme: boyut sabitleme + gri tonlama + kontrast artırma
        h, w = goruntu.shape[:2]
        en_uzun = max(h, w)
        if en_uzun > 1600:
            oran = 1600 / en_uzun
            goruntu = cv2.resize(goruntu, None, fx=oran, fy=oran, interpolation=cv2.INTER_AREA)
        elif en_uzun < 900:
            oran = 1400 / en_uzun
            goruntu = cv2.resize(goruntu, None, fx=oran, fy=oran, interpolation=cv2.INTER_CUBIC)

        gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        kontrastli = clahe.apply(gri)

        # Tesseract OCR (Türkçe + İngilizce)
        ham_metin = pytesseract.image_to_string(
            kontrastli, lang="tur+eng", config="--oem 3 --psm 3"
        )

    bugun = date.today().isoformat()
    prompt = f"""
Bugünün tarihi: {bugun}
Aşağıdaki metin bir duyuru afişinden veya PDF'inden OCR ile çıkarılmıştır.
OCR kaynaklı harf hatalarını bağlama göre düzelt ve etkinlik bilgilerini çıkar.
Metinde yıl belirtilmemişse bugünün tarihine göre en yakın mantıklı yılı kullan.

Metin:
{ham_metin}
"""

    response = gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=EtkinlikBilgisi,
        ),
    )

    sonuc_json = json.loads(response.text)
    return jsonify(sonuc_json), 200


@app.route("/api/events", methods=["POST"])
def create_event():
    veri = request.get_json()
    if not veri or not veri.get("baslik") or not veri.get("tarih"):
        return jsonify({"hata": "baslik ve tarih alanları zorunludur."}), 400

    duzgun_tarih = tarih_duzenle(veri["tarih"])
    if not duzgun_tarih:
        return jsonify({"hata": "Geçersiz tarih formatı. YYYY-AA-GG kullanın."}), 400

    yeni_etkinlik = Event(
        baslik=veri["baslik"],
        tarih=duzgun_tarih,
        saat=veri.get("saat", ""),
        konum=veri.get("konum", ""),
        aciklama=veri.get("aciklama", ""),
    )
    db.session.add(yeni_etkinlik)
    db.session.commit()
    return jsonify(yeni_etkinlik.to_dict()), 201


@app.route("/api/events", methods=["GET"])
def get_events():
    etkinlikler = Event.query.order_by(Event.tarih.asc()).all()
    return jsonify([e.to_dict() for e in etkinlikler]), 200


@app.route("/api/events/<int:event_id>", methods=["DELETE"])
def delete_event(event_id):
    etkinlik = Event.query.get_or_404(event_id)
    db.session.delete(etkinlik)
    db.session.commit()
    return jsonify({"mesaj": "Etkinlik silindi."}), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)