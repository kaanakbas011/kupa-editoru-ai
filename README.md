# kupa-editoru-ai

Kupa Baskı Editörü'nün "Yapay zekâ ile iyileştir" özelliği için gereken dosyalar.
Program bu dosyaları ilk kullanımda buradan indirir ve tarayıcıda saklar; sonra internetsiz çalışır.

## İçerik

| Dosya | Açıklama | Kaynak |
|---|---|---|
| `models/realesr-general-x4v3.onnx` | Hızlı — genel (4×) | [Real-ESRGAN v0.2.5.0](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0) `realesr-general-x4v3.pth` |
| `models/realesrgan-x4plus-anime6b.onnx` | Çizim / logo (4×) | [Real-ESRGAN v0.2.2.4](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.2.4) `RealESRGAN_x4plus_anime_6B.pth` |
| `models/realesrgan-x4plus.onnx` | Güçlü — fotoğraf (4×) | [Real-ESRGAN v0.1.0](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.1.0) `RealESRGAN_x4plus.pth` |
| `models/realesrgan-x2plus.onnx` | Güçlü — fotoğraf (2×) | [Real-ESRGAN v0.2.1](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.1) `RealESRGAN_x2plus.pth` |
| `ort/*` | Tarayıcıda çalıştırıcı | npm `onnxruntime-web@1.31.1` (`dist/`) |

Modeller resmi `.pth` ağırlıklarından `tools-convert-models.py` ile ONNX'e çevrildi
(ağırlıklar fp16 saklanır, giriş/çıkış float32 `[1,3,H,W]`, değerler 0–1).

## Lisanslar

- Real-ESRGAN modelleri: BSD 3-Clause — © Xintao Wang ve katkıda bulunanlar (https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE)
- onnxruntime-web: MIT — © Microsoft Corporation (https://github.com/microsoft/onnxruntime/blob/main/LICENSE)
