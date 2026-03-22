# 📱 EDGE PLAN: On-Device Deployment Strategy

## Goal
To deploy the ArvyaX emotional routing system directly onto user mobile devices (iOS/Android) for offline, privacy-preserving, and zero-latency inference.

---

## 1. Deployment Approach & Optimizations

Our current architecture is intentionally lightweight to support edge deployment:
* **Embeddings:** `all-MiniLM-L6-v2`
* **Models:** `XGBoost` (Classifier & Regressor)
* **Decision Engine:** Heuristic Rule-Based

**Conversion & Optimization Strategy:**
To run this on mobile, the entire pipeline must be converted into a format optimized for mobile hardware (e.g., Apple Neural Engine or Android NNAPI).
1. **Model Conversion:** Convert the `all-MiniLM-L6-v2` PyTorch model and the `XGBoost` models into **ONNX** (Open Neural Network Exchange) format, or directly to **TensorFlow Lite (TFLite)** / **CoreML**.
2. **Quantization:** We will apply **INT8 Quantization** to the embedding model. This reduces the precision of the model weights from 32-bit floating-point to 8-bit integers.

---

## 2. Model Size & Footprint

* **Current Size:** `all-MiniLM-L6-v2` is roughly 90MB. The XGBoost models and decision logic take up less than 1MB combined. 
* **Post-Quantization Size:** By applying INT8 quantization to the transformer model, we can reduce the memory footprint by 4x, bringing the total app payload size for the ML features down to **~22MB - 25MB**. This is well within acceptable limits for a mobile app download.

---

## 3. Latency Expectations

* **Current Latency (CPU):** On a standard laptop CPU, processing text and running inference takes ~30-50ms.
* **Edge Latency:** By utilizing on-device NPUs (Neural Processing Units) via TFLite/CoreML, inference time will remain strictly under **100ms**. 
* **Benefit:** The system will feel instantaneous to the user and can function in "Airplane Mode" (e.g., during a meditation retreat or flight).

---

## 4. Tradeoffs

Deploying to the edge comes with necessary tradeoffs:

1. **Accuracy vs. Size (Quantization Loss):** Moving to INT8 quantization may result in a 1-2% drop in embedding fidelity compared to FP32. However, the rule-based decision engine acts as a safety net to catch minor shifts in probability.
2. **Update Cycle:** Unlike a cloud-hosted API where we can push an updated XGBoost model instantly, updating an on-device model requires pushing an Over-The-Air (OTA) update or requiring the user to download an App Store update. 
3. **Battery Drain:** Running transformer models on-device draws more power than an API call. We mitigate this by using the highly efficient `MiniLM` variant and only triggering inference upon explicit user journal submission, rather than continuous background listening.