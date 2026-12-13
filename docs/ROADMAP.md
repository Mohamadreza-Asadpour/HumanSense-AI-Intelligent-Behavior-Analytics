# Roadmap

Priorities reflect the project's honesty-first, CPU-first philosophy.

## Near term (0.2.x)
- [ ] Camera-calibration flow to convert normalized speeds to m/s (optional homography).
- [ ] Line-crossing / tripwire counting (supervision LineZone integration).
- [ ] Heatmap analytics (trajectory density images + API).
- [ ] Snapshot gallery in the dashboard (event thumbnails).
- [ ] Per-camera config overrides in the database (not just global YAML).
- [ ] WS live-view: multipart WebCodecs path instead of base64 JPEG.

## Mid term (0.3–0.4)
- [ ] NTU RGB+D 120 verified action-map files + real-data training recipe and metrics.
- [ ] Transformer (ST-GCN / attention) activity model option behind the same checkpoint contract.
- [ ] Quantized CPU models (INT8) for 2-3× pipeline throughput.
- [ ] Multi-node mode: camera workers push events/frames to a central API (queue-based).
- [ ] Optional re-identification *prohibition* stays: no biometric identity, ever —
      cross-camera association remains explicitly out of scope by policy.

## Long term
- [ ] Edge export (ONNX / RKNN / CoreML) for on-camera inference.
- [ ] Active-learning loop: operator-confirmed events become training data (with consent workflow).
- [ ] Plugin marketplace-style analyzer packages behind the neutral-event contract.
