# Next Prime Predictor (Hybrid ML + Math)

Yeh project ek **Supervised Machine Learning + Mathematical Verification (Hybrid)** system hai jo kisi bhi integer $X$ (especially ek Prime Number) ko input lekar uske turant baad aane wala **Next Prime Number** predict aur verify karta hai.

---

## 1. Is Project / Model Ka Main Motive Kya Hai?

Hamara core goal bahut simple hai:

$$\text{Next Prime} = X + \hat{y}$$

Jahan:
- **$X$ (Input):** Koi number (jaise ek Prime Number `31`, `1020389`, ya koi bhi integer `32`).
- **$\hat{y}$ (Predicted Gap / Difference):** $X$ aur agle prime ke beech ka fasla.
- **Final Output:** $X + \hat{y}$, yaani agla prime number.

### Example:
- Agar input diya **$X = 31$**
- Model predict kare **$\hat{y} = 6$**
- Toh output hoga: **$31 + 6 = 37$** (jo ki `31` ke baad agla prime number hai).

---

## 2. Dataset Aur Train-Test Split

- **File used:** `first_100000_prime_numbers_and_differences.xlsx`
- **Data range:**
  - Total rows: `100,000` primes (`2` se lekar `1,299,709` tak).
  - Minimum gap: `1` (sirf `2 -> 3` ke liye).
  - Median gap: `10` | Mean gap: `12.997` | Maximum gap: `114`.
- **`Prime Number = 2` ko alag handle kiya gaya hai:**
  - `2` akela **even prime** hai jiska agla prime `3` hai (gap = `1`, odd).
  - `2` ke baad jitne bhi primes hain (`3, 5, 7, 11, ...`), wo sab **odd** hote hain. Do odd numbers ka difference hamesha **even** (`2, 4, 6, 8, ...`) hota hai. Isliye training `Prime Number > 2` (`99,999` rows) par hoti hai.
- **80:20 Sequential Split (`shuffle=False`):**
  - **Training set (80%):** Pehle ~`80,000` primes (`3` se `~1,020,379` tak).
  - **Test set (20%):** Aakhri `20,000` bade unseen primes (`1,020,389` se `1,299,709` tak).
  - `shuffle=False` rakhne ka matlab hai ki hum model ko **future / unseen bade numbers** par honestly test kar rahe hain.

---

## 3. Shuru Mein Model Kyu Fail Ho Raha Tha? (Aur Kaise Improve Hua)

### Stage 1: Baseline Random Forest (`X = Prime Number` only)
- Pehle model ko sirf ek raw column `Prime Number` diya gaya tha aur `shuffle=False` tha.
- **Problem:** Decision Tree / Random Forest training range (`<= 1,020,379`) ke bahar **extrapolate** nahi kar sakte. Test set ke saare primes `1,020,389+` the, isliye har test row ek hi leaf mein gayi aur model har baar same constant **`14.029888`** predict karne laga (`R2 = -0.00003`).

### Stage 2: Number-Theoretic Features + Regression (`HistGradientBoostingRegressor`)
- Raw number ki jagah `log(p)`, modulo features (`p % 6`, `p % 30`, ...), aur small-prime sieve features add kiye.
- **Result:** `R2` `0` se **`0.249`** par aaya aur `MAE` `8.67` se **`7.06`** par gira.
- **Nayi problem:** Regression **average** gap predict karti hai. Jab valid gaps `6` ya `12` hon, toh unka average `10` ya `14` aata hai — jo kai baar **3 ya 5 se katne wale dead numbers** bana deta hai (jaise `1020541 + 14 = 1020555`, jo `5` se divisible hai!). Isliye Exact Match sirf **`6.99%`** tha.

### Stage 3: Candidate Scoring `(p, k)` + Hybrid Verification (Current System)
- Averaging band karke model ko sikhaya gaya ki **har valid candidate `(p, k)` ko score kare** ki kya `p + k` agla prime ho sakta hai.
- Isse **Pure ML Exact Match `68.58%`** (aur **Top-5 Hit `99.66%`**) pahunch gaya, aur **Miller-Rabin verification** jodne se **Hybrid Exact Match `100.00%`** ho gaya!

---

## 4. Non-Math Background Ke Liye Har Math Concept Ki Aasaan Samajh

### 1) Prime Number Aur Prime Gap ($y$) Kya Hai?
- **Prime Number:** Aisa whole number (`> 1`) jo sirf `1` aur khud se divide hota ho (jaise `2, 3, 5, 7, 11, 13, 17, 31, 37`).
- **Composite Number:** Jo kisi aur number se bhi divide ho jaye (jaise `15 = 3 × 5`, `33 = 3 × 11`).
- **Prime Gap:** Do lagatar primes ke beech ka difference. Jaise `31` ke baad agla prime `37` hai, toh gap $= 37 - 31 = 6$.

### 2) Logarithm ($\ln(X)$ / `log_prime`) Aur Prime Number Theorem
- Jaise-jaise numbers bade hote jate hain, primes **door-door** hote jate hain (yaani gaps bade hote jate hain).
- Math ka ek famous theorem (**Prime Number Theorem**) kehta hai ki number $X$ ke aas-paas primes ka average gap lagbhag $\ln(X)$ (natural log of $X$) hota hai:
  - $X = 31$ ke paas $\ln(31) \approx 3.43$ (chhote gaps common hain, jaise `2, 4, 6`).
  - $X = 1,000,000$ ke paas $\ln(10^6) \approx 13.82$ (average gap `14` ke aas-paas hota hai).
- **`k_over_log_prime` ($k / \ln X$):** Yeh batata hai ki candidate gap $k$, us region ke average gap ke muqable kitna chhota ya bada hai. Yeh model ko chhote aur bade dono numbers par ek hi scale par sochne deta hai.

### 3) Modulo / Remainder (`%` — Clock Arithmetic)
Modulo (`A % B`) ka matlab hai: **`A` ko `B` se divide karne par jo remainder (baki) bache**.
- Jaise `31 % 6 = 1` (kyunki $6 \times 5 = 30$, aur `1` bacha).
- **Yeh itna powerful kyu hai?**
  - `3` se bade saare primes ko `6` se divide karne par remainder hamesha sirf **`1` ya `5`** bachta hai (`2, 3, 4` remainder wale numbers `2` ya `3` se kat jate hain).
  - Agar $X \% 6 = 1$ hai (jaise `31`), toh $X + 2$ (`33`) ka remainder `3` hoga — matlab wo **pakka `3` se katega** aur kabhi prime nahi ho sakta!
  - Isi tarah `30 = 2 × 3 × 5` aur `210 = 2 × 3 × 5 × 7` ke remainders (`p_mod_6`, `p_mod_30`, `p_mod_210`, `cand_mod_6`, `cand_mod_30`) model ko pattern dikhate hain ki kaunse gaps `2, 3, 5, 7` se bach kar prime ban sakte hain.

### 4) Sieve / Small-Prime Elimination (`SIEVE_PRIMES` up to `199`)
- Socho tumhare paas `X` ke aage `60` possible even gaps hain (`2, 4, 6, ..., 120`).
- Agar hum pehle hi check kar lein ki `X + k` chhote primes (`3, 5, 7, 11, ..., 199`) mein se kisi se divide hota hai ya nahi:
  - Jo divide ho gaya, wo **pakka prime nahi hai** — use turant reject kar do!
  - Jo in sabse bach gaya, use hum **Survivor (Candidate)** kehte hain.
- **Note:** Agar `X + k` khud chhota prime ho (jaise `3 + 2 = 5`), toh `candidates == q` check use bachaye rakhta hai taaki wo galti se reject na ho.

### 5) Survivor Features (`survivor_rank`, `gap_from_prev_survivor`, `total_survivors_120`)
- **`survivor_rank`:** Maan lo `X = 31` ke baad `33` (`+2`, 3 se kata) aur `35` (`+4`, 5 se kata) reject ho gaye, aur `37` (`+6`) pehla number hai jo bacha — toh `k = 6` ka `survivor_rank = 1` hai. Agla survivor `rank = 2`, uske baad `rank = 3`, etc.
  - Jitna chhota `survivor_rank` (`1` ya `2`), uske agla prime hone ka chance sabse zyada hota hai!
- **`gap_from_prev_survivor`:** Pichle bache hue survivor aur current survivor ke beech kitna gap hai.
- **`total_survivors_120`:** `X + 2` se `X + 120` ke beech total kitne candidates small-prime sieve se bach paye (yeh region ki local prime density dikhata hai).

### 6) Candidate Scoring `(p, k)`, Logit aur Sigmoid Kya Hai?
- **`HistGradientBoostingClassifier`:** Yeh ek tree-based ML algorithm hai jo galtiyon se seekhte hue hundreds of decision trees banata hai. Har candidate `(X, k)` ko dekh kar yeh ek score deta hai ki `X + k` agla prime hoga (`1`) ya nahi (`0`).
- **Logit & Sigmoid:**
  - Linear equation pehle ek raw score (`logit`) nikalti hai jo $-\infty$ se $+\infty$ kuch bhi ho sakta hai.
  - **Sigmoid function** $\sigma(z) = \frac{1}{1 + e^{-z}}$ us raw score ko `0` se `1` (yaani `0%` se `100%` probability) mein badal deta hai.
- **`argmax`:** Jitne bhi surviving candidates hain, unme se jis `k` ki probability **sabse zyada** ho, ML use apna Top-1 guess (`y_hat_ML`) maanti hai.

### 7) Miller-Rabin Primality Test (`is_prime`) Kya Hai?
- Kisi bade number (jaise `1020401` ya `10^15`) ko prime check karne ke liye `2` se $\sqrt{N}$ tak har number se divide karna slow hota hai.
- **Miller-Rabin** ek smart mathematical test hai jo modular power (`pow(a, d, n)`) use karke microseconds mein bata deta hai ki number composite hai ya prime.
- **Deterministic 64-bit Guarantee:** Normally Miller-Rabin probabilistic hota hai, par mathematics mein proven hai ki agar hum **`12` specific base primes** `(2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)` check karein, toh har 64-bit integer ($< 1.84 \times 10^{19}$, aur actually $3.317 \times 10^{24}$ tak) ke liye iska result **100% deterministic (zero error)** hota hai.

---

## 5. Trained Model Ki Equation Aur Decision Logic

Tree models (`HistGradientBoostingClassifier`) seedhe ek algebra equation nahi banate — wo `if / else` trees ka ensemble hote hain. Isliye `uv run main.py equation` command **3 cheezein** dikhati hai:

### A. Master Pipeline Equations
1. **Candidate Probability:**
   $$P(k \mid X) = \text{sigmoid}\big(\text{Model}(X, k)\big)$$
2. **Pure ML Prediction:**
   $$\hat{y}_{\text{ML}} = \arg\max_{k \in \text{Survivors}(X)} P(k \mid X)$$
3. **Hybrid Final Output:**
   $$\text{Next Prime} = X + \hat{y}_{\text{verified}}$$

### B. Learned Logistic Surrogate Equation (Explicit Mathematical Formula)
Model ke behavior ko readable equation mein dekhne ke liye ek Logistic Regression surrogate fit kiya gaya hai (raw feature units mein):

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

**Is equation ka simple matlab:**
- **`-2.180692 * survivor_rank` (Negative weight):** Jaise hi `survivor_rank` badhta hai (`1 -> 2 -> 3`), probability tezi se girti hai. Yaani pehle survivors ke prime hone ka chance sabse high hai.
- **`-3.687346 * k_over_log_prime` (Negative weight):** Agar gap $k$ us region ke average $\ln(X)$ se bahut bada ho, toh uske *pehla* agla prime hone ki probability kam ho jati hai (kyunki beech mein kisi chhote survivor ke prime hone ka chance zyada hota hai).
- **`-0.400915 * log_prime` (Negative weight):** Bade numbers par har single candidate ke prime hone ki base probability thodi kam hoti jaati hai.

### C. Main Model (`HistGradientBoosting`) Permutation Importance
Test set par features ki asli importance:
1. **`survivor_rank`** (`+0.093327`) — Sabse strong signal!
2. **`k_over_log_prime`** (`+0.003593`)
3. **`k`** (`+0.000687`)
4. **`total_survivors_120`** (`+0.000013`)

### D. Depth-3 Decision Tree Rules (Model Kaise Sochta Hai)
```text
|--- survivor_rank <= 1.50        (Matlab 1st surviving candidate)
|   |--- log_prime <= 12.14 -> class: 1  (Likely Next Prime)
|   |--- log_prime >  12.14 -> class: 1  (Likely Next Prime)
|--- survivor_rank >  1.50        (2nd, 3rd... candidates)
|   |--- survivor_rank <= 2.50 -> class: 0
|   |--- survivor_rank >  2.50 -> class: 0
```

---

## 6. Hybrid Kya Hai Aur Step-by-Step Kaise Work Karta Hai?

**Hybrid = Machine Learning (Smart Guess / Ranking) + Math (100% Exact Verification)**

### Why Hybrid?
Prime numbers ka local behavior pseudo-random hota hai. Koi bhi ML model sirf `X` dekh kar yeh confirm nahi kar sakti ki `1020463` kisi bade prime (jaise `211` ya `503`) se divide hota hai ya nahi. Isliye Pure ML 100% exact nahi ho sakti — aur Hybrid is problem ko solve karta hai.

### Step-by-Step Flow (`predict_single` & `find_next_prime_hybrid`):
1. **Input Normalization:**
   - Agar `X < 2` -> seedhe `Next Prime = 2`.
   - Agar `X == 2` -> seedhe `Next Prime = 3`.
   - Agar `X > 2` aur even hai (jaise `32`), toh `base_odd = X - 1` (`31`) lekar odd candidates (`33, 35, 37...`) check karta hai.
2. **Sieve + Feature Building (`build_candidate_dataset`):**
   - `base_odd + 2` se `base_odd + 120` tak ke candidates mein se `SIEVE_PRIMES` (`3..199`) se katne wale numbers hata diye jate hain aur har survivor ke features bante hain.
3. **ML Ranking:**
   - Saved `HistGradientBoostingClassifier` har surviving candidate ko probability score deta hai aur unhe high-to-low rank karta hai (`ML Top-1` sabse upar).
4. **Miller-Rabin Verification (`find_next_prime_hybrid`):**
   - **Step 4a:** ML ke Top-5 ranked gaps par `is_prime(base_odd + gap)` check hota hai. Jo pehla prime mil jaye, wo `best_found_gap` (upper bound) banta hai.
   - **Step 4b (Important Guarantee):** Code `sorted(ranked_offsets)` mein check karta hai ki kya `best_found_gap` se **chhota** koi survivor bhi prime hai (`gap < best_found_gap`). Agar haan, toh wahi chhota prime return hota hai — taaki **kabhi bhi pehla next prime skip na ho!**
   - **Step 4c (Fallback):** Agar `<= 120` tak koi prime nahi mila, toh `while True` loop `122, 124, ...` aage check karke exact next prime dhoondh leta hai.

### Real Examples (Verified Output):
- `X = 31` -> `ML Top-1 = 6` -> `is_prime(37) = True` -> **`Next Prime = 37`**
- `X = 32` (not prime) -> `ML Top-1 = 5` -> `Hybrid Verified = 5` -> **`Next Prime = 37`**
- `X = 1020389` -> `ML Top-1 = 12` -> `Hybrid Verified = 12` -> **`Next Prime = 1020401`**
- `X = 1020431` -> `ML Top-1 = 12` (`1020443` prime nahi tha) -> `Hybrid Verified = 20` -> **`Next Prime = 1020451`**
- `X = 1299709` -> `ML Top-1 = 4` -> `Hybrid Verified = 12` -> **`Next Prime = 1299721`**
- `X = 9999991` (unseen `10M` scale) -> `ML Top-1 = 16` -> `Hybrid Verified = 28` -> **`Next Prime = 10000019`**

---

## 7. Accuracy Comparison & Evaluation Metrics

### Metrics Ka Matlab (Simple Words Mein):
- **MAE (Mean Absolute Error):** Predicted gap aur actual gap ke beech average kitne numbers ka farq hai (jitna kam, utna achha; `0` = perfect).
- **RMSE (Root Mean Squared Error):** Badi galtiyon ko zyada penalty dene wala average error (`0` = perfect).
- **R2 Score:** Model ne data ka kitna pattern samjha (`0` = useless / constant guess, `1` = perfect).
- **Exact Match %:** Kitne `%` cases mein pehle hi guess mein exact agla prime mila.
- **Top-3 / Top-5 Hit %:** Kitne `%` cases mein sahi gap ML ke top-3 ya top-5 guesses ke andar maujood tha.

### Full Evolution Benchmark (20,000 Unseen Test Primes):

| Version / Pipeline | MAE | RMSE | R2 Score | Exact Match % | Top-3 Hit % | Top-5 Hit % |
|---|---:|---:|---:|---:|---:|---:|
| 1. Baseline Random Forest (`X = Prime Number`) | `8.67` | `11.59` | `-0.00003` | — (stuck at `14.03`) | — | — |
| 2. Upgraded Regression (`HistGradientBoostingRegressor`) | `7.06` | `10.04` | `0.249` | `6.99%` | — | — |
| 3. **Pure ML Candidate Scorer `(p, k)`** | `4.46` | `10.33` | — | **`68.58%`** | **`96.89%`** | **`99.66%`** |
| 4. **Hybrid (ML Ranked + Miller-Rabin)** | **`0.00`** | **`0.00`** | — | **`100.00%`** | — | — |

---

## 8. Model Kahaan Fail Hoga? (Exact Limits)

### Pure ML (`ML Top-1 y_hat`) Kahaan Fail Hota Hai (~`31.42%` cases):
1. **Large prime factors (`> 199`):** Agar `X + k` kisi bade prime (`211`, `503`, `997`, ...) se divide hota hai, toh sieve use filter nahi kar pata aur Pure ML use rank-1 de sakti hai.
2. **Training range se bahut bade numbers (`X >> 1.3M`):** `log_prime` `~14.08` tak hi train hua hai. `10^9+` par gaps bade honge aur Pure ML Top-1 accuracy giregi (jaise `9999991` par `ML Top-1 = 16` galat tha, par Hybrid ne `28` sahi nikala).
3. **Gaps `> 120`:** `MAX_CANDIDATE_OFFSET = 120` hone ki wajah se Pure ML `120` se bade gaps ko Top-1 mein score nahi karta.

### Hybrid (`Hybrid Verified y_hat`) Kahaan Fail / Limit Par Aayega:
- **`1` se `9.22 × 10^18` (`int64` limit) tak:** Hybrid **galat answer nahi dega (`100%` exact)**.
- **64-bit limit ke bahar (`X > 9.22 × 10^18`):** `build_candidate_dataset` mein `np.int64` use hota hai — isse bade numbers par **`OverflowError`** aayega. (Aur $3.317 \times 10^{24}$ ke upar 12-base Miller-Rabin strictly deterministic nahi rehta.)

---

## 9. Project Files & Commands

### Files:
- `main.py` — Complete training, evaluation, Miller-Rabin verifier, equation viewer, aur CLI logic.
- `first_100000_prime_numbers_and_differences.xlsx` — Training/testing dataset (`100,000` primes).
- `pyproject.toml` & `uv.lock` — Dependencies (`numpy`, `pandas`, `openpyxl`, `scikit-learn`, Python `>=3.11`).
- `.gitignore` — Excludes `.venv/`, `model.joblib`, aur local unused files from Git.
- `model.joblib` *(auto-generated)* — Train chalane par apne aap save hota hai.

---

## 10. Installation & Project Run Karne Ki Saari Commands

### Prerequisites
- **Python `3.11+`**
- **`uv`** (recommended package manager — ya standard `pip` bhi use kar sakte ho)

### Step 1: Repository Clone & Setup

#### Option A: `uv` ke saath (Recommended)
```bash
git clone <your-repo-url>
cd prime_problem
uv sync
```

#### Option B: Standard `venv` + `pip` ke saath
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

### Step 2: Project Run Karne Ki Saari Commands

*(Agar aap `venv + pip` use kar rahe hain, toh `uv run main.py` ki jagah `python main.py` chalayein.)*

```powershell
# 1. Default run (model train + test evaluation + model.joblib save + examples):
uv run main.py

# 2. Explicitly model train & evaluate karne ke liye:
uv run main.py train

# 3. Kisi bhi integer X ka Next Prime predict karne ke liye (prime ya non-prime dono):
uv run main.py predict 31
uv run main.py predict 32
uv run main.py predict 1020389
uv run main.py predict 9999991

# 4. Trained model ki equation, feature weights, importance aur tree rules dekhne ke liye:
uv run main.py equation

# 5. Interactive mode (terminal mein baar-baar alag X enter karke test karne ke liye, 'q' se exit):
uv run main.py interactive

# 6. Saare CLI options / help dekhne ke liye:
uv run main.py --help
```

> **Note:** Pehli baar `predict`, `equation`, ya `interactive` chalane par agar `model.joblib` maujood nahi hogi, toh script automatically model train karke `model.joblib` save kar legi. Uske baad har prediction turant chalegi.
