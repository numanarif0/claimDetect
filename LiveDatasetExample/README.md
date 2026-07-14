# Canlı Claim Stream Simülasyonu

Bu paket, claim açılışlarını kronolojik olarak simüle eden tamamen sentetik bir demo veri setidir.

- `incoming_claim_stream.csv`: Parça/işçilik satırlarıyla ham olay akışı; target ve karar sonrası kolonlar yoktur.
- `claim_inference_snapshot.csv`: Claim başına tek satırlık model girdisi.
- `claim_ground_truth.csv`: Sonradan oluşan gerçek sonuç; canlı tahmin sırasında modele verilmemelidir.
- `stream_claims.py`: Terminal üzerinden akışı canlandıran örnek script.

Boyut: 300 claim, 1194 detay satırı. Sınıflar: ONAY=210, RED=52, MANUEL_ONAY=38.

Çalıştırma:
```bash
python stream_claims.py --speed 0.05
```
