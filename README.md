# Next Prime Predictor (Hybrid ML + Math)

This project is a **Supervised Machine Learning + Mathematical Verification (Hybrid)** system that takes any integer $X$ (typically a prime number), predicts the gap $\hat{y}$ to the next prime, and outputs the verified **Next Prime Number**.

---

## 1. Main Goal & Motivation

The core objective of this project is straightforward:

$$\text{Next Prime} = X + \hat{y}$$

Where:
- **$X$ (Input):** An integer (e.g., a prime number like `31`, `1020389`, or even a non-prime like `32`).
- **$\hat{y}$ (Predicted Gap / Difference):** The distance between $X$ and the next prime number.
- **Final Output:** $X + \hat{y}$, which is the exact next prime greater than $X$.

### Simple Example:
- Input: **$X = 31$**
- Predicted gap: **$\hat{y} = 6$**
- Output: **$31 + 6 = 37$** (the next prime after `31`).

---

## 2. Dataset & Train-Test Split

- **File used:** `first_100000_prime_numbers_and_differences.xlsx`
- **Dataset summary:**
  - Total rows: `100,000` primes (from `2` up to `1,299,709`).
  - Minimum gap: `1` (only for `2 -> 3`).
  - Median gap: `10` | Mean gap: `12.997` | Maximum gap: `114`.
- **Why `Prime Number = 2` is handled separately:**
  - `2` is the only **even** prime number, so `2 -> 3` is the only odd gap (`1`).
  - Every prime greater than `2` (`3, 5, 7, 11, ...`) is **odd**, and the difference between two odd numbers is always **even** (`2, 4, 6, 8, ...`). Therefore, the ML model trains on `Prime Number > 2` (`99,999` rows), while `X <= 2` is handled directly by exact rules.
- **80:20 Sequential Split (`shuffle=False`):**
  - **Training set (80%):** First ~`80,000` primes (`3` up to `~1,020,379`).
  - **Test set (20%):** Last `20,000` larger unseen primes (`1,020,389` up to `1,299,709`).
  - Using `shuffle=False` tests whether the model genuinely generalizes to **larger, unseen numbers** rather than memorizing nearby numbers.

---

## 3. Why the Initial Algorithm Failed (and How It Evolved)

### Stage 1: Baseline Random Forest (`X = Prime Number` only)
- Initially, the model received only one raw column (`Prime Number`) with `shuffle=False`.
- **Problem:** Tree-based models (Random Forest, Gradient Boosting) **cannot extrapolate** beyond the maximum value seen during training (`<= 1,020,379`). Every test prime (`>= 1,020,389`) fell into the exact same leaf node and predicted the exact same constant **`14.029888`** (`R2 = -0.00003`).

### Stage 2: Number-Theoretic Features + Regression (`HistGradientBoostingRegressor`)
- Replaced raw `Prime Number` with scale-invariant features: `log(p)`, modular remainders (`p % 6`, `p % 30`, ...), and small-prime sieve flags.
- **Result:** `R2` jumped from `~0` to **`0.249`**, and `MAE` dropped from `8.67` to **`7.06`**.
- **Remaining problem:** Regression predicts the **average** gap. When valid gaps are `6` or `12`, their average lands near `10` or `14` — often creating obvious multiples of `3` or `5` (for example, `1020541 + 14 = 1020555`, which ends in `5`!). As a result, Exact Match was only **`6.99%`**.

### Stage 3: Candidate Scoring `(p, k)` + Hybrid Verification (Current System)
- Instead of averaging gaps, the model scores **each valid surviving candidate `(p, k)`** individually.
- This lifted **Pure ML Exact Match to `68.58%`** (and **Top-5 Hit Rate to `99.66%`**), and adding **Miller-Rabin verification** brought the **Hybrid Exact Match to `100.00%`**.

---

## 4. Every Math Concept Explained Simply (For Non-Math Readers)

### 1) Prime Number & Prime Gap ($y$)
- **Prime Number:** A whole number greater than `1` that can only be divided evenly by `1` and itself (e.g., `2, 3, 5, 7, 11, 13, 17, 31, 37`).
- **Composite Number:** A number that has other divisors (e.g., `15 = 3 × 5`, `33 = 3 × 11`).
- **Prime Gap:** The distance between two consecutive primes. Since `37` is the next prime after `31`, the prime gap is $37 - 31 = 6$.

### 2) Logarithm ($\ln(X)$ / `log_prime`) & the Prime Number Theorem
- As numbers grow larger, primes become **more spread out**, meaning average gaps get larger.
- A famous result in mathematics (**Prime Number Theorem**) states that near a number $X$, the average gap between primes is approximately $\ln(X)$ (the natural logarithm of $X$):
  - Near $X = 31$, $\ln(31) \approx 3.43$ (small gaps like `2, 4, 6` are common).
  - Near $X = 1,000,000$, $\ln(10^6) \approx 13.82$ (average gap is around `14`).
- **`k_over_log_prime` ($k / \ln X$):** Measures whether a candidate gap $k$ is small or large *relative to the local average* around $X$. This helps the model work consistently across both small and large numbers.

### 3) Modulo / Remainder (`%` — Clock Arithmetic)
Modulo (`A % B`) simply means: **the remainder left over after dividing `A` by `B`**.
- Example: `31 % 6 = 1` (because $6 \times 5 = 30$, with `1` left over).
- **Why it matters:**
  - Every prime greater than `3` leaves a remainder of either **`1` or `5`** when divided by `6` (numbers with remainders `0, 2, 3, 4` are divisible by `2` or `3`).
  - If $X \% 6 = 1$ (like `31`), then $X + 2$ (`33`) has remainder `3`, so it is **guaranteed to be divisible by `3`** and can never be prime!
  - Using remainders for `6`, `30` (`2 × 3 × 5`), and `210` (`2 × 3 × 5 × 7`) — namely `p_mod_6`, `p_mod_30`, `p_mod_210`, `cand_mod_6`, `cand_mod_30` — lets the model spot divisibility patterns immediately.

### 4) Sieve / Small-Prime Elimination (`SIEVE_PRIMES` up to `199`)
- Suppose we consider `60` even candidate offsets after $X$: `2, 4, 6, ..., 120`.
- Before running ML, we check whether `X + k` is divisible by any small prime (`3, 5, 7, 11, ..., 199`):
  - If it is divisible, it is **definitely composite**, so we discard it immediately.
  - Any offset `k` that passes all checks is called a **Survivor**.
- *(Edge-case guard: if `X + k` itself equals a small prime `q` — e.g., `3 + 2 = 5` — the `(candidates == q)` check keeps it alive.)*

### 5) Survivor Features (`survivor_rank`, `gap_from_prev_survivor`, `total_survivors_120`)
- **`survivor_rank`:** Suppose after `X = 31`, `33` (`+2`, divisible by `3`) and `35` (`+4`, divisible by `5`) are eliminated, and `37` (`+6`) is the first number to survive. Then `k = 6` has `survivor_rank = 1`. The next surviving candidate gets `rank = 2`, and so on.
  - Lower `survivor_rank` (`1` or `2`) has the highest chance of being the actual next prime.
- **`gap_from_prev_survivor`:** Distance between the current surviving candidate and the previous surviving candidate.
- **`total_survivors_120`:** How many candidates survive between `X + 2` and `X + 120`, measuring local prime density.

### 6) Candidate Scoring `(p, k)`, Logit, Sigmoid & `argmax`
- **`HistGradientBoostingClassifier`:** A tree-based ML algorithm that builds an ensemble of decision trees to score each surviving `(X, k)` pair with a probability between `0` and `1` of `X + k` being the next prime.
- **Logit & Sigmoid:**
  - A linear formula produces a raw score (`logit`) ranging from $-\infty$ to $+\infty$.
  - The **Sigmoid function** $\sigma(z) = \frac{1}{1 + e^{-z}}$ converts that raw score into a probability between `0` and `1` (`0%` to `100%`).
- **`argmax`:** Picks the surviving offset `k` with the **highest predicted probability** as the ML Top-1 prediction ($\hat{y}_{\text{ML}}$).

### 7) Deterministic Miller-Rabin Primality Test (`is_prime`)
- Testing a large number by dividing it by every number up to $\sqrt{N}$ is slow.
- **Miller-Rabin** is a fast number-theoretic test using modular exponentiation (`pow(a, d, n)`) that checks primality in microseconds.
- **100% Deterministic Guarantee for 64-bit Integers:** While Miller-Rabin is probabilistic in general, it is mathematically proven that testing the **12 prime bases** `(2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)` produces **zero false positives (100% exact)** for every 64-bit integer (in fact, up to $3.317 \times 10^{24}$).

---

## 5. Trained Model Equations & Decision Logic

Tree ensembles (`HistGradientBoostingClassifier`) make decisions using `if / else` splits rather than a single algebraic equation. Therefore, `uv run main.py equation` displays **three complementary views**:

### A. Master Pipeline Equations
1. **Candidate Probability:**
   $$P(k \mid X) = \text{sigmoid}\big(\text{Model}(X, k)\big)$$
2. **Pure ML Prediction:**
   $$\hat{y}_{\text{ML}} = \arg\max_{k \in \text{Survivors}(X)} P(k \mid X)$$
3. **Hybrid Final Output:**
   $$\text{Next Prime} = X + \hat{y}_{\text{verified}}$$

### B. Learned Logistic Surrogate Equation (Explicit Formula in Raw Units)
A Logistic Regression surrogate fitted on the exact same candidate features gives an explicit algebraic formula:

$$\begin{aligned}
\text{logit}(P) &= +8.269304 \\
&\quad + 0.287177 \cdot k \\
&\quad - 0.400915 \cdot \text{log\_prime} \\
&\quad - 3.687346 \cdot \text{k\_over\_log\_prime} \\
&\quad - 2.180692 \cdot \text{survivor\_rank} \\
&\quad + 0.003019 \cdot \text{gap\_from\_prev\_survivor} \\
&\quad + 0.003591 \cdot \text{total\_survivors\_120} \\
&\quad - 0.000396 \cdot \text{p\_mod\_6} \\
&\quad - 0.000038 \cdot \text{p\_mod\_30} \\
&\quad - 0.000013 \cdot \text{p\_mod\_210} \\
&\quad + 0.002788 \cdot \text{cand\_mod\_6} \\
&\quad - 0.000051 \cdot \text{cand\_mod\_30}
\end{aligned}$$

$$P(\text{Next Prime} = X + k) = \frac{1}{1 + e^{-\text{logit}(P)}}$$

**What the main weights mean in plain English:**
- **`-2.180692 * survivor_rank` (Negative):** Higher ranks (`2, 3, 4...`) drop rapidly in probability — the earliest surviving candidates are much more likely to be the next prime.
- **`-3.687346 * k_over_log_prime` (Negative):** When $k$ is large compared to $\ln(X)$, it is less likely to be the *first* prime after $X$ (because an earlier survivor usually becomes prime first).
- **`-0.400915 * log_prime` (Negative):** As numbers grow larger, any individual candidate has a slightly lower baseline chance of being prime.

### C. Main Model (`HistGradientBoosting`) Permutation Importance
Measured importance on unseen test candidates:
1. **`survivor_rank`**: `+0.093327` (strongest signal by far)
2. **`k_over_log_prime`**: `+0.003593`
3. **`k`**: `+0.000687`
4. **`total_survivors_120`**: `+0.000013`

### D. Depth-3 Decision Tree Rules (Surrogate Approximation)
```text
|--- survivor_rank <= 1.50        (First surviving candidate)
|   |--- log_prime <= 12.14 -> class: 1  (Likely Next Prime)
|   |--- log_prime >  12.14 -> class: 1  (Likely Next Prime)
|--- survivor_rank >  1.50        (2nd, 3rd... candidates)
|   |--- survivor_rank <= 2.50 -> class: 0
|   |--- survivor_rank >  2.50 -> class: 0
```

---

## 6. What Is Hybrid & How Does It Work Step-by-Step?

**Hybrid = Machine Learning (Smart Candidate Ranking) + Math (100% Exact Verification)**

### Why Hybrid?
Locally, prime gaps behave pseudo-randomly. No ML model can look only at $X$ and deduce whether `1020463` is divisible by an unseen larger prime like `211` or `503`. Pure ML therefore cannot reach 100% accuracy on its own — Hybrid combines ML's ranking power with deterministic verification.

### Step-by-Step Execution (`predict_single` & `find_next_prime_hybrid`):
1. **Input Normalization:**
   - If `X < 2`, immediately return `Next Prime = 2`.
   - If `X == 2`, immediately return `Next Prime = 3`.
   - If `X > 2` and even (e.g., `32`), normalize to `base_odd = X - 1` (`31`) so odd candidates `>= X + 1` are scored cleanly.
2. **Sieve & Feature Generation (`build_candidate_dataset`):**
   - Evaluates `base_odd + 2` through `base_odd + 120`, removes multiples of `SIEVE_PRIMES` (`3..199`), and computes features for each survivor.
3. **ML Ranking:**
   - The saved `HistGradientBoostingClassifier` assigns probabilities to every surviving candidate and ranks them from highest to lowest (`ML Top-1` first).
4. **Miller-Rabin Verification (`find_next_prime_hybrid`):**
   - **Step 4a:** Tests `is_prime(base_odd + gap)` on ML's top-5 ranked candidates. As soon as a prime is found, it sets `best_found_gap` as an upper bound.
   - **Step 4b (Smallest-Prime Guarantee):** Checks any remaining surviving candidates **strictly smaller than `best_found_gap`** in ascending order. If a smaller prime exists, it returns that smaller prime so no earlier prime is ever skipped.
   - **Step 4c (Fallback):** If all gaps `<= 120` are composite, a `while True` loop checks `122, 124, ...` until the exact next prime is found.

### Verified Examples:
- `X = 31` -> `ML Top-1 = 6` -> `Hybrid Verified = 6` -> **`Next Prime = 37`**
- `X = 32` (not prime) -> `ML Top-1 = 5` -> `Hybrid Verified = 5` -> **`Next Prime = 37`**
- `X = 1020389` -> `ML Top-1 = 12` -> `Hybrid Verified = 12` -> **`Next Prime = 1020401`**
- `X = 1020431` -> `ML Top-1 = 12` (`1020443 = 41 × 24889` is composite) -> `Hybrid Verified = 20` -> **`Next Prime = 1020451`**
- `X = 1299709` -> `ML Top-1 = 4` -> `Hybrid Verified = 12` -> **`Next Prime = 1299721`**
- `X = 9999991` (unseen `10M` scale) -> `ML Top-1 = 16` -> `Hybrid Verified = 28` -> **`Next Prime = 10000019`**

---

## 7. Accuracy Comparison & Evaluation Metrics

### Metrics Explained Simply:
- **MAE (Mean Absolute Error):** Average absolute difference between predicted gap and actual gap (lower is better; `0` = perfect).
- **RMSE (Root Mean Squared Error):** Like MAE, but penalizes large errors more heavily (`0` = perfect).
- **R2 Score:** How much variance the model explains (`0` = no better than guessing the mean, `1` = perfect).
- **Exact Match %:** Percentage of test primes where the very first guess equals the exact next prime.
- **Top-3 / Top-5 Hit %:** Percentage of test primes where the true gap appears inside ML's top-3 or top-5 ranked candidates.

### Benchmark Across All Stages (20,000 Unseen Test Primes):

| Version / Pipeline | MAE | RMSE | R2 Score | Exact Match % | Top-3 Hit % | Top-5 Hit % |
|---|---:|---:|---:|---:|---:|---:|
| 1. Baseline Random Forest (`X = Prime Number`) | `8.67` | `11.59` | `-0.00003` | — (constant `14.03`) | — | — |
| 2. Upgraded Regression (`HistGradientBoostingRegressor`) | `7.06` | `10.04` | `0.249` | `6.99%` | — | — |
| 3. **Pure ML Candidate Scorer `(p, k)`** | `4.46` | `10.33` | — | **`68.58%`** | **`96.89%`** | **`99.66%`** |
| 4. **Hybrid (ML Ranked + Miller-Rabin)** | **`0.00`** | **`0.00`** | — | **`100.00%`** | — | — |

---

## 8. Where Can the Model Fail? (Known Limitations)

### Where Pure ML (`ML Top-1 y_hat`) Fails (~`31.42%` of cases):
1. **Large prime factors (`> 199`):** If `X + k` is divisible by a prime larger than `199` (e.g., `211`, `503`, `997`), the small-prime sieve cannot filter it out, so Pure ML may rank it #1.
2. **Inputs much larger than training scale (`X >> 1.3M`):** The model trained on primes up to `1.3M` (`log_prime ≈ 14.08`). At scales like `10^9+`, average gaps are wider and Pure ML Top-1 accuracy drops (for instance, on `9999991`, `ML Top-1` guessed `16` while Hybrid verified `28`).
3. **Gaps `> 120`:** Because `MAX_CANDIDATE_OFFSET = 120`, Pure ML never ranks gaps larger than `120` in Top-1 (Hybrid's fallback loop still handles them accurately).

### Where Hybrid (`Hybrid Verified y_hat`) Has Technical Limits:
- **Between `1` and `9.22 × 10^18` (`int64` max):** Hybrid will **not** return a wrong prime (`100%` exact).
- **Above `int64` limit (`X > 9.22 × 10^18`):** `build_candidate_dataset` casts inputs to `np.int64`, so numbers larger than $2^{63} - 1$ will raise an **`OverflowError`**. (Additionally, above $3.317 \times 10^{24}$, the 12-base Miller-Rabin check is no longer strictly deterministic.)

---

## 9. Project Structure

- `main.py` — Complete training, evaluation, deterministic Miller-Rabin verifier, equation viewer, and CLI logic.
- `first_100000_prime_numbers_and_differences.xlsx` — Training/testing dataset (`100,000` primes).
- `pyproject.toml` & `uv.lock` — Dependencies (`numpy`, `pandas`, `openpyxl`, `scikit-learn`, Python `>=3.11`).
- `.gitignore` — Excludes `.venv/`, `model.joblib`, and unused local files from Git.
- `model.joblib` *(auto-generated)* — Saved model bundle created automatically when training runs.

---

## 10. Installation & Run Commands

### Prerequisites
- **Python `3.11+`**
- **`uv`** (recommended package manager — or standard `pip`)

### Step 1: Clone & Install Dependencies

#### Option A: Using `uv` (Recommended)
```bash
git clone <your-repo-url>
cd prime_problem
uv sync
```

#### Option B: Using standard `venv` + `pip`
```bash
git clone <your-repo-url>
cd prime_problem
python -m venv .venv

# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install numpy pandas openpyxl scikit-learn
```

### Step 2: Run Commands

*(If you are using `venv + pip`, replace `uv run main.py` with `python main.py`.)*

```powershell
# 1. Default run (trains model, prints evaluation benchmarks, saves model.joblib, runs examples):
uv run main.py

# 2. Explicitly train & evaluate the model:
uv run main.py train

# 3. Predict the next prime for any integer X (prime or composite):
uv run main.py predict 31
uv run main.py predict 32
uv run main.py predict 1020389
uv run main.py predict 9999991

# 4. Inspect the model equation, surrogate weights, feature importances, and tree rules:
uv run main.py equation

# 5. Start interactive mode (enter integers repeatedly; type 'q' to quit):
uv run main.py interactive

# 6. View all CLI options:
uv run main.py --help
```

> **Note:** On your first `predict`, `equation`, or `interactive` run, if `model.joblib` does not exist yet, the script will automatically train once and save `model.joblib`. Subsequent predictions run in milliseconds.
