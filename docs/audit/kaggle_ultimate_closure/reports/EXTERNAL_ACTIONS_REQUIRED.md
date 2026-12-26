# External Actions Required
**Generated (UTC):** `2026-12-26T14:17:51.745069+00:00`  
**Execution Environment:** `LOCAL_WORKSTATION` (is_kaggle=False)  
**Commit SHA:** `07406a2de3d7341a9ce9e0ee600526abce3c91ab`  
**Branch:** `feat/nexus-slm-ultimate-closure`

1. **Cloud GPU (`>=15 GB VRAM`):** Execute `notebooks/NEXUS_SLM_ULTIMATE_CLOSURE.ipynb` on Kaggle T4/P100/L4 with licensed HI/HG training data.
2. **Commercial Rights:** Obtain legal counsel sign-off + first-party/licensed HI/HG support dataset.
3. **GAP-02 Human Study:** Obtain IRB reference, deploy `deploy/annotation_portal/`, recruit 6 bilingual reviewers + adjudicators, collect 600 submissions / 300 pairs.
4. **G8 Shadow Pilot:** Execute partner DPA, provision CA TLS 1.3 cert, Vault/KMS, TLS Redis (`rediss://`), QA tokens, and run 5,000 live tickets over >=14 days.
5. **Python Runtime:** Deploy production strictly on Python `>=3.11` (`python:3.15-slim-trixie`) and refresh `pip-audit` online.
