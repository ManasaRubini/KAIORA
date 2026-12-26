# Kaiora — ISL Dataset Research, Provenance & Licensing Audit

**Phase:** Phase 2 — Task 2.1  
**Date:** 2026-12-26  
**Status:** Audit complete — awaiting user confirmation of target dataset & initial vocabulary before Task 2.2.

> **Important Research Integrity Note:** All dataset counts, licenses, and sources below are compiled from published metadata and repositories cited in the references section. Actual file counts, signer IDs, missing labels, and exact embedded `LICENSE` files **must** be re-verified locally after download before training any model.

---

## 1. Publicly Available ISL Datasets Compared

| Dataset | Type | Published Scale | Signers / Provenance | Verified License | Fit for Kaiora Prototype |
| --- | --- | --- | --- | --- | --- |
| **INCLUDE / INCLUDE-50** *(AI4Bharat, IIT Madras — ACM MM 2020)* | Isolated word signs | ~4,287 videos, 263 word signs (15 categories); `INCLUDE-50` subset = 50 signs | Deaf students at St. Louis School for the Deaf, Adyar, Chennai (strong Tamil Nadu regional relevance) | **CC BY 4.0** *(Zenodo record `4010759`; repo code MIT)* | **Best Phase 2/3 baseline** — manageable size, clear labels, open license, includes MediaPipe baseline scripts |
| **ISL-CSLTR** *(Elakkiya & Natarajan — Mendeley Data 2021)* | **Continuous** sentence-level | 700 sentence-level videos, 100 sentences, 18,863 sentence-level frames, 1,036 word-level images | Mendeley summary lists 7 signers total (describes 2 native signers from Navajeevan Residential School, AP + 4 SASTRA student volunteers, TN — **verify exact signer count on download**) | **CC BY 4.0** | **Best Phase 3 continuous/boundary evaluation set** — annotated sentence-level videos with time boundaries |
| **CISLR** *(EMNLP 2022, Exploration Lab / IIT Kanpur)* | Isolated word signs | ~4,700 word/gloss classes | Compiled with native/certified ISL sources; Hugging Face gated terms | **CC BY-NC-SA 4.0** *(non-commercial research only)* | Useful later for vocabulary expansion / unknown-sign OOD testing; too sparse per class for initial LSTM baseline |
| **ISLTranslate** | Continuous phrase/sentence translation | ~31k video–sentence pairs | Largely derived from ISLRTC educational videos | **CC BY-NC-SA 4.0** *(verify upstream ISLRTC terms before redistribution)* | Too large/heavy for initial Phase 2 laptop pipeline; reference for Phase 4+ |
| **iSign** *(ACL 2024 Findings)* | Comprehensive continuous benchmark | >118,000 video–sentence/phrase pairs (incorporates CISLR for word recognition) | Primarily ISLRTC & Deaf Enabled Foundation materials; Hugging Face gated access | **CC BY-NC-SA 4.0** *(non-commercial research only)* | Long-term scaling benchmark; impractical for quick local Phase 2/3 prototyping |

---

## 2. Recommended Strategy for Kaiora (Incremental & Realistic)

1. **Primary Isolated Baseline (Phase 2 → Phase 3):** **`INCLUDE-50`** (CC BY 4.0, Zenodo `4010759`).
   - Start with a **focused, validated subset of 10–20 everyday communication signs** (e.g., greetings, help/clarification, yes/no, thank you, please, basic needs) rather than claiming all 263 classes immediately.
   - Because recordings come from Chennai signers, regional relevance to Tamil Nadu users is high — still verify meanings with an ISL-fluent reviewer before deploying any user-facing labels.
2. **Primary Continuous / Boundary Testing Set (Phase 3):** **`ISL-CSLTR`** (CC BY 4.0, Mendeley Data).
   - Crucial because Kaiora requires **continuous sequence recognition** and **sign boundary detection**, not isolated clip classification alone.
   - Note: check actual signer IDs and resolve the documented "7 signers vs 2+4" note directly inside the downloaded archive metadata before creating signer-independent splits.
3. **Optional Unknown-Sign / OOD Pool (Phase 3):** Hold out unused classes from `INCLUDE` (outside our chosen 10–20 vocabulary) as realistic **unknown/unsupported signs** to calibrate unknown-sign rejection honestly!
4. **Custom Consented Webcam Validation Set (Phase 2 Task 2.4):** Record **landmarks only** (no raw video saved by default) from consenting local signers to test real webcam framing, lighting, and MediaPipe jitter independent of studio datasets.

---

## 3. Licensing, Privacy & Consent Checklist

- [x] Prefer **CC BY 4.0** (`INCLUDE`, `ISL-CSLTR`) for academic prototype flexibility with proper attribution.
- [ ] Re-read the exact `LICENSE` / `README` bundled inside each downloaded dataset before use.
- [ ] **Never** redistribute raw third-party videos in Git (`ml_pipeline/data/raw/` is already git-ignored).
- [ ] **Never** mix `CC BY-NC-SA 4.0` data into any future commercial release without separate licensing clearance.
- [ ] Verify **signer consent** and anonymize signer identifiers (`signer_01`, `signer_02`, ...) for any self-recorded webcam landmark sequences.
- [ ] **Prevent data leakage:** Split strictly **by signer ID** (`train` signers ≠ `val` signers ≠ `test` signers). Document explicitly if a downloaded subset lacks signer IDs rather than silently assuming random splits are signer-independent.

---

## 4. Known Linguistic & Technical Limitations

1. **ISL is an independent natural language:** Do not assume word-for-word alignment between ISL signs and Tamil or English grammar.
2. **Regional variation:** Signs recorded in Chennai (`INCLUDE`), Andhra Pradesh / Tamil Nadu (`ISL-CSLTR`), and Delhi/ISLRTC (`iSign`/`ISLTranslate`) can differ lexically. Document dataset origin alongside any evaluation metric.
3. **Co-articulation & transitions:** Continuous signing does not guarantee neat pauses between signs; isolated accuracy on `INCLUDE-50` will **not** predict real-world continuous accuracy on `ISL-CSLTR` or live webcam calls.
4. **Validated response videos (Phase 5):** Only expert-reviewed signing clips may be added to `isl_assets/videos/validated/`; never fabricate signing animations for unsupported expressions.

---

## 5. References

- **INCLUDE:** Sridhar, A., Ganesan, R. G., Kumar, P., & Khapra, M. (2020). *INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition.* ACM Multimedia (MM '20). Zenodo record `4010759`. GitHub: `https://github.com/AI4Bharat/INCLUDE`.
- **ISL-CSLTR:** Elakkiya, R., & Natarajan, B. (2021). *ISL-CSLTR: Indian Sign Language Dataset for Continuous Sign Language Translation and Recognition.* Mendeley Data.
- **CISLR:** Joshi, A., et al. (2022). *CISLR: Corpus for Indian Sign Language Recognition.* EMNLP 2022.
- **iSign:** Joshi, A., et al. (2024). *iSign: A Benchmark for Indian Sign Language Processing.* ACL 2024 Findings.
