# Kurtarma aracı ve bileklik: iki küçük araştırma

Sayfalar: [selfpy.github.io/arac-ve-bileklik](https://selfpy.github.io/arac-ve-bileklik/)

| | Araç | Bileklik |
|---|---|---|
| **Soru** | Yerde kıpırdamadan yatan bir insanın yalnız bir parçası görününce, hazır bir yapay zekâ onu buluyor mu? Işık azalınca ne oluyor? | Ucuz nabız sensörünün sağlıklı insanda verdiği boş alarmda önce neye bakmalı: sensöre mi, yazılıma mı? |
| **Ölçüm** | 6 görünüm (bütün vücut, yalnız baş, kol ve el, gövde, bacak ve ayak, hiçbir yeri) × 3 uzaklık × 3 ışık = kişi başı 54 çekim; her sette bir de boş oda. Kamera yerden yaklaşık 15 cm yukarıda | 144 boş alarm ve 48 temiz kayıt; ayrıca 12 kayıt iki kez gösterilir. Tek soru: "Nabız atımlarını tek tek sayabilir misin?" |
| **Kim ölçüyor** | dört kişi, kendi evinde | iki kişi, birbirinden habersiz |

## Gizlilik
- Araç: fotoğraflar telefondan çıkmaz. Yapay zekâ tarayıcının içinde çalışır; dışarı yalnız sayılar gider.
- Bileklik: cevaplar tarayıcıda durur; dışarı yalnız kısa bir kod gider. Bu çalışma tanı koymaz.

## Kullanılan açık kaynaklar
| Ne | Kaynak | Lisans |
|---|---|---|
| YOLOX-nano (değiştirilmedi) | [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) 0.1.1rc0 | Apache-2.0 |
| SSDLite320 MobileNetV3 (ağırlıklar aynı; ONNX'e çevrildi, 16 bit) | [pytorch/vision](https://github.com/pytorch/vision) | BSD-3-Clause |
| ONNX Runtime Web 1.31.1 (bellek üst sınırı 1 GB'a indirildi, dosya sıkıştırıldı) | [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) | MIT |
| WF-PPG nabız kayıtları (seçildi, süzüldü, 50 Hz) | Ho, Pham, Saeed, Ma (2025), [10.6084/m9.figshare.27011998](https://doi.org/10.6084/m9.figshare.27011998), makale [10.1038/s41597-025-04453-7](https://doi.org/10.1038/s41597-025-04453-7) | CC BY 4.0 |

Lisans metinleri `lisans/` klasöründe. Isınma defterlerinin kaynakları kendi içlerinde yazılı.

## In English
Two small measurements for a student project. **Vehicle:** which visible body part lets a ready-made detector find a person lying still, seen from about 15 cm above the floor, in bright, dim and dark light? Photos never leave the phone. **Bracelet:** when a cheap pulse sensor raises a false rhythm alarm in a healthy person at rest, can a human still count the beats (look at the software first) or not (look at the sensor and the strap first)? Two raters look at the same recordings independently.
