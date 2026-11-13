# Source use authorization evidence

H49 cannot use the TradingView-labeled XAUUSD history for model training or testing until a reviewer records explicit written authorization. No authorization is currently evidenced.

When valid written evidence becomes available, keep an unmodified copy in this directory and create `xauusd_ml_authorization.json` with:

```json
{
  "status": "AUTHORIZED",
  "review_status": "APPROVED",
  "reviewed_by": "<human reviewer>",
  "reviewed_at": "<ISO-8601 timestamp>",
  "source": "tradingview",
  "instrument": "XAUUSD",
  "permitted_uses": ["machine_learning_training", "machine_learning_testing"],
  "protocol_id": "quant_xau_reported_volume_incremental_v1",
  "protocol_sha256": "<exact frozen protocol hash>",
  "evidence_path": "<relative evidence filename>",
  "evidence_sha256": "<sha256 of evidence file bytes>",
  "reviewed_evidence_sha256": "<same sha256 after human review>"
}
```

The Airflow task checks the same manifest from the mounted operational path `logs/research/prospective/xauusd_ml_authorization.json`; its evidence file must be present beside the manifest and match both recorded hashes. The manifest must cite the exact active protocol ID and SHA-256 and a human reviewer must attest to the exact evidence bytes. The software validates this structured attestation and hashes; it cannot independently determine the legal meaning of the evidence. Keep an archived, hash-identical copy under `docs/source_use/`. Future event records include the authorization manifest and evidence hashes.
