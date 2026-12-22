# Conners' CPT-II · Interactive Web Implementation & ADHD Screening Classifier

An interactive, self-contained implementation of **Conners' Continuous Performance Test II (CPT-II)** built with **Python 3.12 + Streamlit**, integrating a supervised ADHD classification pipeline trained on the **HYPERAKTIV** clinical dataset and packaged as a multi-architecture **Docker** container (`linux/amd64` and `linux/arm64`) for portable execution on Windows, macOS, and Linux.

---

## 1. Scientific Background: CPT-II & the HYPERAKTIV Dataset

This project is an experimental companion to `ARC_project` and `MLS_project`, grounded in the **HYPERAKTIV** clinical dataset (**Hicks et al., 2021**; available at [Simula Datasets](https://datasets.simula.no/hyperaktiv/) and [OSF](https://osf.io/3agwr/)), which combines psychiatric assessments, motor activity (actigraphy), heart-rate variability (HRV), and computerized **Conners' Continuous Performance Test II (CPT-II)** records from adult patients evaluated for ADHD.

### How the CPT-II Paradigm Works

The CPT-II is a computerized **Go/No-Go** neurocognitive test designed to objectively measure **sustained attention**, **response inhibition (impulsivity)**, **reaction-time consistency**, and **vigilance over time**:

- **Task rule:** Single capital letters flash briefly at the center of the screen for **`250 ms`**. The participant must press the **Spacebar** (or click/tap) as quickly and accurately as possible for **every letter (Go targets, 90%)**, and **withhold their response** whenever the letter **`X` (No-Go non-target, 10%)** appears.
- **Standard Protocol (`full` mode):** **360 trials** (~14 minutes) organized into **6 blocks × 3 sub-blocks × 20 trials** (18 Go letters + 2 `X` letters per sub-block). Within every block, the three sub-blocks use randomized **Inter-Stimulus Intervals (ISIs)** of **`1 s`**, **`2 s`**, and **`4 s`** to test adaptation to changing stimulus pacing.
- **Quick Demo Protocol (`demo` mode):** **60 trials** (~2.3 minutes; 2 blocks × 3 sub-blocks × 10 trials) preserving the exact `1 s / 2 s / 4 s` ISIs and `90% / 10%` Go/No-Go ratio.
- **Response classification & quality control:**
  - **Valid Hit:** Response to a Go letter with `RT ≥ 100 ms`.
  - **Omission Error (Inattention):** Failure to respond to a Go letter (`RT = -1`).
  - **Commission Error (Impulsivity):** Erroneous response to the No-Go letter `X`.
  - **Perseveration:** Anticipatory or repetitive response with `RT < 100 ms`.
  - **Session Validity Rule:** Follows the clinical quality filter used in HYPERAKTIV (`Raw Score Omissions < 300` on 360 trials, i.e., omission ratio `< 83.3%`) to exclude invalid or disconnected sessions.

---

## 2. Classification Features & Current Model (`MLS_project`)

After completing the test, the application automatically extracts the exact **8 tabular features** engineered in `MLS_project` from the trial-by-trial sequence and demographic survey to run binary classification (**Control Profile — Class 0** vs. **ADHD-Compatible Profile — Class 1**):

| Feature | Definition / Formula | Cognitive / Clinical Dimension |
| :--- | :--- | :--- |
| `SEX` | `0` = Female, `1` = Male | Demographic covariate (HYPERAKTIV coding) |
| `AGE` | Age group (`1`: 17–29, `2`: 30–39, `3`: 40–49, `4`: 50+) | Demographic covariate (auto-mapped from age in years) |
| `omission_rate` | `Omissions / Total Go Trials` (`0.0–1.0`) | **Inattention** / lapses of sustained focus |
| `commission_rate` | `Commissions / Total No-Go 'X' Trials` (`0.0–1.0`) | **Impulsivity** / inhibitory control failure |
| `hit_rt_mean` | Mean reaction time of valid Go hits (`ms`, `RT ≥ 100 ms`) | Overall **processing & motor speed** |
| `hit_rt_std` | Standard deviation of valid Go hit RTs (`ms`) | **Absolute intra-individual variability** |
| `hit_rt_cv` | `hit_rt_std / (hit_rt_mean + 1e-6)` | **Normalized attentional instability** (independent of base speed) |
| `fatigue_rt_diff` | `Mean Hit RT (Final Block) − Mean Hit RT (Block 1)` (`ms`) | **Cognitive fatigue / vigilance decrement** over time |

- **Current deployed model:** `Pipeline(RobustScaler(), RandomForestClassifier(max_depth=2, min_samples_leaf=2, random_state=42))` stored in `models/best_model.joblib`.
- **Cross-validation benchmark (`MLS_project`, `n = 97` HYPERAKTIV adults, 5×5 Repeated Stratified CV):** `OOF ROC-AUC = 0.789`, `Accuracy = 73.2%`, `F1-macro = 0.732`.
- **Additional CPT-II raw metrics computed for the dashboard & CSV export:** `Hit SE`, `VarSE`, Signal Detection Theory `d'` (detectability) and `β` (response style), `Perseverations`, and linear slopes `HitRTBlock`, `HitSEBlock`, `HitRTIsi`, and `HitSEIsi`.

---

## 3. Installing Docker (Windows, macOS & Linux)

This application is published as a multi-architecture container image (`linux/amd64` and `linux/arm64`), so it runs natively on Windows PCs, Intel & Apple Silicon Macs, and Linux systems.

### Windows (10 / 11 — x64 & ARM64)
1. Install **Docker Desktop for Windows** using `winget` in PowerShell (or download the installer from [docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop/)):
   ```powershell
   winget install -e --id Docker.DockerDesktop
   ```
2. Follow the setup wizard and ensure the **WSL 2 backend** is enabled (restart if prompted).
3. Launch **Docker Desktop** and verify in PowerShell:
   ```powershell
   docker --version
   ```

### macOS (Apple Silicon M1–M4 & Intel)
1. Install **Docker Desktop for Mac** via Homebrew (or download the `.dmg` for your chip architecture from [docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop/)):
   ```bash
   brew install --cask docker
   ```
2. Open **Docker** from Applications and wait until the engine status shows *Running*.
3. Verify in Terminal:
   ```bash
   docker --version
   ```

### Linux (Ubuntu / Debian & Fedora / RHEL)

- **Ubuntu / Debian:**
  ```bash
  sudo apt update
  sudo apt install -y ca-certificates curl
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
  ```
- **Fedora:**
  ```bash
  sudo dnf install -y docker-cli containerd docker-compose-plugin
  sudo systemctl enable --now docker
  sudo usermod -aG docker "$USER"
  ```
  *(Log out and log back in after `usermod` so your user can run `docker` without `sudo`.)*
- **Podman alternative (rootless Linux):** Every `docker run` command below also works as a drop-in replacement using `podman run`.

---

## 4. Quick Start: Run on Any Computer (Single Command)

No repository clone, Python installation, or external database is required. Pull and run the published container directly:

```bash
docker run --rm -p 8501:8501 ghcr.io/a1252765/cpt_ii_project:latest
```

Then open **http://localhost:8501** in your web browser.

### Optional Runtime Flags

- **Persist session files on your host machine:**
  ```bash
  # macOS / Linux
  docker run --rm -p 8501:8501 \
    -v "$(pwd)/cpt_sessions:/app/data/sessions" \
    ghcr.io/a1252765/cpt_ii_project:latest
  ```
  ```powershell
  # Windows PowerShell
  docker run --rm -p 8501:8501 `
    -v "${PWD}/cpt_sessions:/app/data/sessions" `
    ghcr.io/a1252765/cpt_ii_project:latest
  ```

- **Enable the private Global Statistics & Database Admin page** (protected by password):
  ```bash
  docker run --rm -p 8501:8501 \
    -e CPT_ADMIN_PASSWORD="your-strong-password" \
    -v "$(pwd)/cpt_sessions:/app/data/sessions" \
    ghcr.io/a1252765/cpt_ii_project:latest
  ```

- **Share results via QR code on your local Wi-Fi network:** pass your host computer's LAN IP via `CPT_PUBLIC_URL` (or edit the *URL base para el QR* field directly in the dashboard):
  ```bash
  docker run --rm -p 8501:8501 \
    -e CPT_PUBLIC_URL="http://192.168.1.50:8501" \
    ghcr.io/a1252765/cpt_ii_project:latest
  ```

---

## 5. Full Stack with MongoDB (`docker compose`)

To persist completed real sessions in **MongoDB 7** alongside the local backup in `data/sessions/`:

```bash
git clone https://github.com/a1252765/CPT_II_project.git
cd CPT_II_project
cp .env.example .env
# Edit .env and set CPT_ADMIN_PASSWORD
docker compose up -d
```

To build the image locally instead of pulling from GHCR:

```bash
docker compose up --build -d
```

---

## 6. Key Application Features

- **Millisecond-accurate stimulus runner:** Custom bidirectional HTML/JS Streamlit component (`performance.now()` + `requestAnimationFrame`) capturing Spacebar or click/touch responses locally in the browser with zero network jitter.
- **Privacy notice & pre-test survey:** Mandatory informed consent gate, collision-free auto-generated participant IDs (`CPT-YYMMDDHHMMSS-XXXXXX`) for concurrent LAN sessions, and a pre-test survey collecting age, sex, prior ADHD diagnosis, current ADHD medication status, and optional name/email.
- **Simulation safeguard:** The **Simular sesión** button lets reviewers inspect the full dashboard in memory without ever persisting synthetic data to MongoDB or disk.
- **Interpretable dashboard & 100% offline reports:**
  - Interactive Plotly charts (Hit RT by block, Hit RT by ISI, RT distribution histogram, and trial-by-trial timeline), personalized reading interpretations, and a full variable glossary (`hit_rt_cv`, `fatigue_rt_diff`, `d'`, `β`, etc.).
  - **Standalone offline HTML report** with embedded `Plotly.js` (renders charts with no internet connection), LAN **QR code** viewer, Variable Dictionary CSV, trial-level CSV, and `ARC_project`-compatible CSV (`;` delimiter, `utf-8-sig`, `Trial1..360` / `Response1..360`).
- **Private Global Statistics page (`pages/1_Estadisticas_Globales.py`):** Password-protected admin view (`CPT_ADMIN_PASSWORD`) showing aggregate cohort statistics, interactive charts, consolidated CSV export, and selective or bulk record deletion.

---

## 7. Next Experiments: Benchmarking Additional Tree-Based Models

The current classifier uses a shallow `RandomForestClassifier` (`max_depth=2`, `OOF ROC-AUC = 0.789`) selected to control overfitting on the original `n = 97` HYPERAKTIV sample. The next experimental phase will evaluate additional tree-based architectures to test whether stronger generalization and calibration can be achieved—both on HYPERAKTIV and on newly collected real CPT-II sessions:

- **Candidate tree ensembles to benchmark:**
  - **Gradient Boosted Decision Trees:** `XGBoost`, `LightGBM`, `CatBoost`, and scikit-learn's `HistGradientBoostingClassifier` with strong regularization (`max_depth`, `min_child_weight`, `subsample`, L1/L2 penalties) tailored for small-to-medium clinical tabular cohorts.
  - **Randomized & Bagged Ensembles:** `ExtraTreesClassifier` and balanced/cost-sensitive `RandomForest` variants.
- **Feature & evaluation upgrades:**
  - Test adding richer CPT-II biomarkers already computed by this app (`VarSE`, `d'`, `Beta`, `HitRTBlock`, `HitRTIsi`, and `Perseverations`) alongside medication-status stratification (`on_medication`).
  - Keep strict **Repeated Nested Stratified Cross-Validation (5×5)** with probability calibration (Platt/isotonic) and Brier score / ROC-AUC / PR-AUC tracking in MLflow so any replacement model must demonstrably outperform the current `RandomForestClassifier` baseline before replacing `models/best_model.joblib`.

---

## 8. Local Development (`uv`)

```bash
uv sync
cp .env.example .env
uv run streamlit run app.py
```

### Linting & Unit Tests

```bash
uv run ruff check src pages tests app.py
uv run pytest -v
```

---

## 9. Official Dataset Access & References

The original HYPERAKTIV raw CSV files (`CPT_II_ConnersContinuousPerformanceTest.csv`, `patient_info.csv`, `features.csv`, actigraphy, and HRV series) are **not** redistributed inside this repository in accordance with their original **CC BY-NC 4.0** license. You can obtain the official dataset directly from:

- **Simula Datasets Portal:** [https://datasets.simula.no/hyperaktiv/](https://datasets.simula.no/hyperaktiv/)
- **Open Science Framework (OSF) Data Mirror:** [https://osf.io/3agwr/](https://osf.io/3agwr/)
- **Official Simula Companion Repository:** [https://github.com/simula/hyperaktiv](https://github.com/simula/hyperaktiv)

### References

- **Hicks, S. A., Stautland, A., Fasmer, O. B., Førland, W., Hammer, H. L., Halvorsen, P., Mjeldheim, K., Oedegaard, K. J., Osnes, B., Syrstad, V. E. G., Riegler, M. A., & Jakobsen, P. (2021).** *HYPERAKTIV: An Activity Dataset from Adult Patients with Attention-Deficit/Hyperactivity Disorder (ADHD)*. In *Proceedings of the 12th ACM Multimedia Systems Conference (MMSys '21)*. Association for Computing Machinery. [https://doi.org/10.1145/3458305.3478454](https://doi.org/10.1145/3458305.3478454)
- **Conners, C. K. (2000).** *Conners' Continuous Performance Test II (CPT II) computer program for Windows technical guide and software manual*. Multi-Health Systems.

```bibtex
@inproceedings{hicks2021hyperaktiv,
  author    = {Hicks, Steven A. and Stautland, Andrea and Fasmer, Ole Bernt and F{\o}rland, Wenche and Hammer, Hugo Lewi and Halvorsen, P{\aa}l and Mjeldheim, Kristin and Oedegaard, Ketil Joachim and Osnes, Berge and Syrstad, Vigdis Elin Gi{\ae}ver and Riegler, Michael A. and Jakobsen, Petter},
  title     = {{HYPERAKTIV}: An Activity Dataset from Adult Patients with Attention-Deficit/Hyperactivity Disorder ({ADHD})},
  booktitle = {Proceedings of the 12th ACM Multimedia Systems Conference (MMSys '21)},
  year      = {2021},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3458305.3478454}
}
```

> **Disclaimer:** This software is intended strictly for **academic, educational, and experimental** purposes. It computes raw CPT-II metrics and an experimental machine-learning probability score; it does **not** include proprietary Conners' normative $T$-score tables and must **not** be used for medical or psychological diagnosis.
