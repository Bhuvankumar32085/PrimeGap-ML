# Next Prime Predictor (Hybrid ML + Math) — Complete Mathematical Documentation

Yeh project ek **Supervised Machine Learning + Deterministic Mathematical Verification (Hybrid)** system hai jo kisi bhi integer $X$ ko input lekar uske turant baad aane wala **Next Prime Number** predict, rank aur mathematically verify karta hai.

Is `README.md` ka goal hai ki **bina kisi strong math background ke bhi** koi reader basic arithmetic se lekar Sieve Filtering, Feature Engineering, Gradient Boosted Trees, Sigmoid Probabilities, aur Miller-Rabin Primality Test tak har equation aur har calculation khud calculator par verify kar sake.

---

## Table of Contents

- [1. Project Overview](#1-project-overview)
- [2. Complete Algorithm Workflow](#2-complete-algorithm-workflow)
- [3. Mathematical Foundations](#3-mathematical-foundations)
- [4. Sieve Filtering – Complete Mathematics](#4-sieve-filtering--complete-mathematics)
- [5. Complete Feature Engineering Mathematics](#5-complete-feature-engineering-mathematics)
- [6. Machine Learning Mathematics](#6-machine-learning-mathematics)
- [7. Miller-Rabin Primality Test](#7-miller-rabin-primality-test)
- [8. Smallest Prime Guarantee](#8-smallest-prime-guarantee)
- [9. Complete Numerical Walkthrough](#9-complete-numerical-walkthrough)
- [10. Mathematical Limitations, Accuracy & Discrepancies](#10-mathematical-limitations-accuracy--discrepancies)
- [11. Project Structure, Installation & Run Commands](#11-project-structure-installation--run-commands)

---

## 1. Project Overview

### Yeh Project Kya Hai?
Yeh ek Python-based **Next Prime Prediction System** ([main.py](main.py)) hai jo `first_100000_prime_numbers_and_differences.xlsx` dataset (`100,000` prime numbers, `2` se `1,299,709` tak) par train hota hai aur kisi bhi integer $X$ ke baad turant aane wala agla prime number nikalta hai.

### Yeh Kaunsi Problem Solve Karta Hai?
Core mathematical relationship:

$$\text{Next Prime} = X + \hat{y}$$

- **$X$ (Input):** Koi bhi integer (jaise `31`, `32`, `1020457`).
- **$\hat{y}$ (Predicted / Verified Gap):** $X$ aur agle prime ke beech ki doori (distance).
- **Final Output:** $X + \hat{y}$.

**Example:** Agar $X = 31$ ho aur gap $\hat{y} = 6$ ho, toh $\text{Next Prime} = 31 + 6 = 37$.

### Prime Prediction Kya Hai aur Isme ML Ka Role Kya Hai?
- **Prime Prediction:** Diye gaye $X$ ke liye yeh andaza lagana ki agla prime kitne steps ($k$) aage milega.
- **ML Ka Role (`HistGradientBoostingClassifier`):** Sirf ML directly exact factorization nahi kar sakti, isliye ML ka kaam **smart ranking** hai. Chhote primes se bachne wale candidate offsets $k$ ko ML model probability ke hisaab se sort karta hai — taaki sabse likely gaps sabse pehle test hon (`68.58%` baar Top-1 sahi hota hai aur `99.66%` baar Top-5 mein sahi gap mil jata hai).

### Prediction vs Mathematical Verification Mein Farq

| Aspect | Pure ML Prediction ($\hat{y}_{\text{ML}}$) | Mathematical Verification ($\hat{y}_{\text{verified}}$) |
|---|---|---|
| **Kaise kaam karta hai** | Past prime gaps ke patterns se probability score nikalta hai | Number theory (Miller-Rabin) se check karta hai ki number sach mein prime hai ya nahi |
| **Galti ho sakti hai?** | Haan — kyunki bade factors (`> 199`) ko ML dekh nahi sakti (`68.58%` exact on unseen test primes) | Nahi (within `int64` limit) — deterministic mathematical proof deta hai (`100.00%` exact) |
| **Project mein role** | Candidates ko probability order mein rank karna | Top candidates ko verify karke **exact smallest next prime** lock karna |

---

## 2. Complete Algorithm Workflow

Jab tum `predict_single(bundle, input_x)` ([main.py](main.py#L171-L207)) call karte ho, toh data exact is pipeline se guzarta hai:

```mermaid
flowchart TD
    A["Input Integer X"] --> B{"X < 2 or X == 2?"}
    B -- "X < 2" --> C["Return Next Prime = 2"]
    B -- "X == 2" --> D["Return Next Prime = 3"]
    B -- "X > 2" --> E{"Is X even (X % 2 == 0)?"}
    E -- "Yes" --> F["base_odd = X - 1, shift = 1"]
    E -- "No" --> G["base_odd = X, shift = 0"]
    F --> H["Generate 60 Even Offsets k = 2, 4, ..., 120"]
    G --> H
    H --> I["Sieve Filtering: Reject base_odd + k divisible by SIEVE_PRIMES (3..199)"]
    I --> J["Build 11 Math Features for each Surviving (base_odd, k)"]
    J --> K["ML Scoring: HistGradientBoostingClassifier.predict_proba"]
    K --> L["Rank Survivors Descending by Probability"]
    L --> M["Phase 1: Test Top-5 Ranked Candidates with Miller-Rabin is_prime()"]
    M --> N{"Any Prime Found in Top-5?"}
    N -- "Yes" --> O["Set best_found_gap = First Prime Found"]
    N -- "No" --> P["best_found_gap = None"]
    O --> Q["Phase 2: Check Remaining Survivors < best_found_gap Ascending"]
    P --> Q
    Q --> R{"Smaller Prime Found?"}
    R -- "Yes" --> S["Return Smaller Prime (base_odd + gap)"]
    R -- "No" --> T{"best_found_gap exists?"}
    T -- "Yes" --> U["Return base_odd + best_found_gap"]
    T -- "No (gap > 120)" --> V["Phase 3 Fallback: Check gap = 122, 124, ... with is_prime()"]
    V --> W["Return First Prime Found"]
```

---

## 3. Mathematical Foundations

Har formula padhne se pehle yeh `9` basic math concepts samajh lo. Project mein **factorial ($n!$)** kahin use nahi hota, isliye hum sirf wahi concepts cover kar rahe hain jo sach mein `main.py` mein use hue hain.

### 3.1 Odd aur Even Numbers
1. **Simple Definition:** Jo whole number `2` se poora divide ho jaye wo **Even** (`..., -2, 0, 2, 4, 6, ...`), aur jisme `1` remainder bache wo **Odd** (`..., 1, 3, 5, 7, 9, ...`).
2. **Project Mein Zaroorat:** `2` ke baad har prime number odd hota hai. Do odd numbers ka difference hamesha **even** hota hai, isliye odd base se aage badhne ke liye sirf even offsets ($k = 2, 4, 6, \dots$) check karne hote hain.
3. **Basic Example:** `31` odd hai, `37` odd hai.
4. **Step-by-Step Calculation:** $37 - 31 = 6$, aur $6 \div 2 = 3$ (remainder `0` $\implies$ `6` even hai).
5. **Code Application:** `base_odd = input_x - 1 if input_x % 2 == 0 else input_x` ([main.py](main.py#L192)) aur `CANDIDATE_OFFSETS = np.arange(2, 122, 2)` ([main.py](main.py#L18)).

### 3.2 Prime aur Composite Numbers
1. **Simple Definition:**
   - **Prime Number:** `1` se bada aisa whole number jo sirf `1` aur khud se poora divide ho (jaise `2, 3, 5, 7, 11, 37`).
   - **Composite Number:** `1` se bada aisa number jiske `2` se zyada divisors hon (jaise `15 = 3 × 5`). Note: `0` aur `1` na prime hain na composite.
2. **Project Mein Zaroorat:** Hamara poora project agla Prime dhoondhne aur Composite numbers ko reject karne par bana hai.
3. **Basic Example:** `33` composite hai; `37` prime hai.
4. **Step-by-Step Calculation:** $33 = 3 \times 11$ (do chhote factors mile $\implies$ composite). `37` ko `2, 3, 4, 5, 6` kisi se divide karo toh remainder `0` nahi aata ($\sqrt{37} \approx 6.08$ tak koi divisor nahi $\implies$ prime).
5. **Code Application:** `_generate_small_primes(199)` ([main.py](main.py#L22-L29)) aur `is_prime(n)` ([main.py](main.py#L35-L67)).

### 3.3 Factors aur Multiples
1. **Simple Definition:** Agar $A = B \times C$ (jahan $A, B, C$ integers hain), toh $B$ aur $C$ ko $A$ ke **factors** kehte hain, aur $A$ ko $B$ (aur $C$) ka **multiple** kehte hain.
2. **Project Mein Zaroorat:** Agar koi candidate `X + k` kisi chhote prime `q` ka multiple hai (aur `X + k != q`), toh wo pakka composite hai aur reject ho jata hai.
3. **Basic Example:** `35` ke factors `5` aur `7` hain; `35`, `5` ka multiple hai.
4. **Step-by-Step Calculation:** $35 = 5 \times 7 \implies$ `5` factor hai, `35` multiple hai.
5. **Code Application:** Sieve loop mein har small prime `q` ke multiples reject kiye jate hain ([main.py](main.py#L79-L80)).

### 3.4 Divisibility
1. **Simple Definition:** Agar $A$ ko $B$ se divide karne par bilkul poora bhaag jaye (remainder $= 0$), toh kehte hain "$A$, $B$ se divisible hai" ($B \mid A$).
2. **Project Mein Zaroorat:** Divisibility check hi Sieve Filtering aur Miller-Rabin ke quick composite check ki base hai.
3. **Basic Example:** Kya `1020459`, `3` se divisible hai?
4. **Step-by-Step Calculation:** $1020459 \div 3 = 340153$ with remainder `0` (shortcut check: digits ka sum $1+0+2+0+4+5+9 = 21$, aur $21$ bhi `3` se divisible hai!).
5. **Code Application:** `candidates % q != 0` ([main.py](main.py#L80)) aur `if n % p == 0: return False` ([main.py](main.py#L46-L47)).

### 3.5 Division aur Remainder
1. **Simple Definition:** Jab kisi number $A$ ko $B$ ($B > 0$) se divide karte hain, toh quotient $Q$ aur remainder $R$ milte hain:
   $$A = B \times Q + R, \qquad 0 \le R < B$$
2. **Project Mein Zaroorat:** Remainder $R = 0$ hone par candidate reject hota hai; aur non-zero remainders ML ko batate hain ki candidate kis small-prime cycle par baitha hai.
3. **Basic Example:** `31` ko `6` se divide karo.
4. **Step-by-Step Calculation:** $31 = 6 \times 5 + 1 \implies Q = 5$, Remainder $R = 1$.
5. **Code Application:** `primes % 6`, `primes % 30`, `primes % 210` ([main.py](main.py#L104-L108)).

### 3.6 Modulo Arithmetic (`%`)
1. **Simple Definition:** `A mod B` (Python mein `A % B`) ka seedha matlab hai **$A$ ko $B$ se divide karne par aane wala remainder $R$** (ghadi ke 12-hour clock ki tarah numbers cycle hote hain).
   - Congruence notation: $A \equiv R \pmod B$ ka matlab hai $A \bmod B = R \bmod B$.
2. **Project Mein Zaroorat:**
   - Modulo `6` (`2 × 3`), `30` (`2 × 3 × 5`), aur `210` (`2 × 3 × 5 × 7`) ek hi saath bata dete hain ki number `2, 3, 5, 7` se bacha hai ya nahi.
   - Miller-Rabin mein bhi saari calculations `mod n` mein hoti hain taaki numbers billions digits ke na ban jayein.
3. **Basic Example:** $(31 + 6) \bmod 6 = 37 \bmod 6$.
4. **Step-by-Step Calculation:**
   - Pehle $31 \bmod 6 = 1$ aur $6 \bmod 6 = 0$.
   - Dono ko jodo: $(1 + 0) \bmod 6 = 1$. Check: $37 = 6 \times 6 + 1 \implies 1$.
5. **Code Application:** `p_mod_6`, `p_mod_30`, `p_mod_210`, `cand_mod_6`, `cand_mod_30` ([main.py](main.py#L104-L108)) aur `pow(a, d, n)` ([main.py](main.py#L58)).

### 3.7 Exponents aur Powers ($a^b$)
1. **Simple Definition:** $a^b$ ka matlab hai base $a$ ko khud se $b$ baar multiply karna.
   - $2^1 = 2$, $2^3 = 2 \times 2 \times 2 = 8$.
2. **Project Mein Zaroorat:** Miller-Rabin test mein har number $n$ ke liye $n - 1 = d \times 2^s$ likha jata hai aur $a^d \bmod n$ compute hota hai.
3. **Basic Example:** $2^5$ aur $24 = 3 \times 2^3$.
4. **Step-by-Step Calculation:** $24 \div 2 = 12 \to 12 \div 2 = 6 \to 6 \div 2 = 3$ (odd mil gaya!). Teen baar `2` se divide hua, isliye $d = 3, s = 3$, aur $3 \times 2^3 = 3 \times 8 = 24$.
5. **Code Application:** `while d % 2 == 0: d //= 2; s += 1` aur `pow(a, d, n)` ([main.py](main.py#L51-L58)).

### 3.8 Natural Logarithm ($\ln(x)$)
1. **Simple Definition:** $\ln(x)$ (jise $\log_e(x)$ bhi kehte hain, jahan $e \approx 2.7182818$) puchhta hai: *"$e$ ko khud se kitni baar (power mein) multiply karein ki $x$ mile?"*
   - Agar $e^y = x$, toh $\ln(x) = y$.
2. **Project Mein Zaroorat:** **Prime Number Theorem** kehta hai ki kisi bade number $X$ ke aas-paas primes ka average gap lagbhag $\ln(X)$ hota hai. Jab $X$ `31` se `1,000,000` hota hai, toh average gap `3.43` se `13.82` badh jata hai — `ln(X)` model ko yeh scale batata hai.
3. **Basic Example:** $\ln(31)$ vs $\ln(1000000)$.
4. **Step-by-Step Calculation:**
   - $e^{3.433987} \approx 31 \implies \ln(31) \approx 3.433987$.
   - $e^{13.815511} \approx 1,000,000 \implies \ln(1000000) \approx 13.815511$.
   - Notice: Number `32,258×` bada hua, par $\ln(X)$ sirf `4×` bada hua!
5. **Code Application:** `log_p = np.log(kept_primes)` aur `kept_k / log_p` ([main.py](main.py#L93-L100)).

### 3.9 Probability, Log-Odds (`logit`) aur Sigmoid ($\sigma$)
1. **Simple Definition:**
   - **Probability $P$:** `0` se `1` (`0%` se `100%`) ke beech likelihood.
   - **Odds:** $\frac{P}{1 - P}$ (jeete ke chance divided by haarne ke chance).
   - **Logit (Raw Score $F(x)$):** $\ln\left(\frac{P}{1 - P}\right)$ — yeh $-\infty$ se $+\infty$ tak kuch bhi ho sakta hai.
   - **Sigmoid:** Logit ko wapas `0..1` probability mein badalne ki machine:
     $$\sigma(z) = \frac{1}{1 + e^{-z}}$$
2. **Project Mein Zaroorat:** `HistGradientBoostingClassifier` aur `LogisticRegression` trees/weights jodne ke liye raw score (`logit`) use karte hain, aur end mein `sigmoid` se `0..1` ranking score nikalte hain.
3. **Basic Example:** Agar $z = 0$ ho, toh $\sigma(0)$ kya hoga?
4. **Step-by-Step Calculation:** $\sigma(0) = \frac{1}{1 + e^0} = \frac{1}{1 + 1} = \frac{1}{2} = 0.50$ (`50%`).
5. **Code Application:** `classifier.predict_proba(X_cand)[:, 1]` ([main.py](main.py#L196)) aur `extract_linear_equation` ([main.py](main.py#L210-L226)).

---

## 4. Sieve Filtering – Complete Mathematics

### Starting Number $X$ aur Normalization
Code har integer $X$ ko accept karta hai ([main.py](main.py#L171-L194)):
- Agar $X < 2$: seedhe `Next Prime = 2` return hota hai.
- Agar $X = 2$: seedhe `Next Prime = 3` return hota hai.
- Agar $X > 2$ aur even hai ($X \% 2 == 0$, jaise `32`):
  $$\text{base\_odd} = X - 1, \qquad \text{shift} = X - \text{base\_odd} = 1$$
  Taaki `base_odd + 2, base_odd + 4, ...` hamesha odd numbers (`X + 1, X + 3, ...`) check karein.
- Agar $X > 2$ aur odd hai (jaise `1020457`):
  $$\text{base\_odd} = X, \qquad \text{shift} = 0$$

### Why Even Offsets $k = 2, 4, 6, \dots, 120$?
Kyunki `base_odd` hamesha **odd** hota hai:
- $\text{Odd} + \text{Odd} = \text{Even}$ (`> 2` par koi even number prime nahi ho sakta).
- $\text{Odd} + \text{Even} = \text{Odd}$ (sirf odd numbers hi prime ban sakte hain).

Code `CANDIDATE_OFFSETS = np.arange(2, 122, 2)` ([main.py](main.py#L17-L18)) banata hai:
$$\text{Total Offsets} = \frac{120 - 2}{2} + 1 = 60 \text{ offsets}$$

Har offset $k$ ke liye candidate banta hai:
$$\text{Candidate} = \text{base\_odd} + k$$

**`120` hi kyu?** `first_100000_prime_numbers_and_differences.xlsx` dataset mein maximum prime gap `114` hai (`train` max gap `114`, `test` max gap `106`), isliye `120` rakhne se dataset ke `100%` prime gaps cover ho jate hain.

### Small Primes Sieve (`SIEVE_PRIMES`, `3..199`)
`_generate_small_primes(199)` ([main.py](main.py#L22-L32)) `3` se `199` tak saare **`45` odd primes** banata hai:
`3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199`.

Har candidate `C = base_odd + k` par yeh condition check hoti hai ([main.py](main.py#L79-L80)):
$$\text{alive}(C) = \bigwedge_{q \in \text{SIEVE\_PRIMES}} \big((C == q) \lor (C \bmod q \neq 0)\big)$$

- Agar $C \neq q$ aur $C \bmod q == 0$: matlab $C$, prime $q$ ka multiple hai $\implies$ **Rejected (Composite)**.
- Agar $C == q$: matlab candidate khud chhota prime $q$ hai (jaise `3 + 2 = 5`), toh reject nahi hoga.
- Jo sab `45` checks pass kar jaye, wo **Survivor** hai.

### Quick Warm-Up Example (`X = 31`, first 6 offsets `k = 2..12`)
- `k = 2` $\to 33 = 3 \times 11$ (**Rejected by 3**)
- `k = 4` $\to 35 = 5 \times 7$ (**Rejected by 5**)
- `k = 6` $\to 37$ (kisi `3..199` se nahi kata $\implies$ **Survived**)
- `k = 8` $\to 39 = 3 \times 13$ (**Rejected by 3**)
- `k = 10` $\to 41$ (**Survived**)
- `k = 12` $\to 43$ (**Survived**)

### Complete 60-Candidate Sieve Table (`X = 1020457`)
`60` mein se **`48` candidates reject** hote hain aur exactly **`12` survivors** bachte hain: **`6, 16, 34, 42, 60, 64, 72, 84, 96, 100, 102, 120`**.

<details>
<summary><strong>Click to expand: Complete 60-row Sieve Table for X = 1020457 (all k = 2 to 120 verified)</strong></summary>

| Offset $k$ | Candidate ($1020457 + k$) | Smallest Dividing Prime $q \le 199$ | Exact Multiplication | Result |
|---:|---:|---:|---|---|
| 2 | 1020459 | 3 | $3 \times 340153 = 1020459$ | Rejected |
| 4 | 1020461 | 13 | $13 \times 78497 = 1020461$ | Rejected |
| **6** | **1020463** | — | None in `3..199` | **Survived (#1)** |
| 8 | 1020465 | 3 | $3 \times 340155 = 1020465$ | Rejected |
| 10 | 1020467 | 7 | $7 \times 145781 = 1020467$ | Rejected |
| 12 | 1020469 | 61 | $61 \times 16729 = 1020469$ | Rejected |
| 14 | 1020471 | 3 | $3 \times 340157 = 1020471$ | Rejected |
| **16** | **1020473** | — | None in `3..199` | **Survived (#2)** |
| 18 | 1020475 | 5 | $5 \times 204095 = 1020475$ | Rejected |
| 20 | 1020477 | 3 | $3 \times 340159 = 1020477$ | Rejected |
| 22 | 1020479 | 179 | $179 \times 5701 = 1020479$ | Rejected |
| 24 | 1020481 | 7 | $7 \times 145783 = 1020481$ | Rejected |
| 26 | 1020483 | 3 | $3 \times 340161 = 1020483$ | Rejected |
| 28 | 1020485 | 5 | $5 \times 204097 = 1020485$ | Rejected |
| 30 | 1020487 | 13 | $13 \times 78499 = 1020487$ | Rejected |
| 32 | 1020489 | 3 | $3 \times 340163 = 1020489$ | Rejected |
| **34** | **1020491** | — | None in `3..199` | **Survived (#3)** |
| 36 | 1020493 | 17 | $17 \times 60029 = 1020493$ | Rejected |
| 38 | 1020495 | 3 | $3 \times 340165 = 1020495$ | Rejected |
| 40 | 1020497 | 37 | $37 \times 27581 = 1020497$ | Rejected |
| **42** | **1020499** | — | None in `3..199` | **Survived (#4)** |
| 44 | 1020501 | 3 | $3 \times 340167 = 1020501$ | Rejected |
| 46 | 1020503 | 11 | $11 \times 92773 = 1020503$ | Rejected |
| 48 | 1020505 | 5 | $5 \times 204101 = 1020505$ | Rejected |
| 50 | 1020507 | 3 | $3 \times 340169 = 1020507$ | Rejected |
| 52 | 1020509 | 7 | $7 \times 145787 = 1020509$ | Rejected |
| 54 | 1020511 | 47 | $47 \times 21713 = 1020511$ | Rejected |
| 56 | 1020513 | 3 | $3 \times 340171 = 1020513$ | Rejected |
| 58 | 1020515 | 5 | $5 \times 204103 = 1020515$ | Rejected |
| **60** | **1020517** | — | None in `3..199` | **Survived (#5)** |
| 62 | 1020519 | 3 | $3 \times 340173 = 1020519$ | Rejected |
| **64** | **1020521** | — | None in `3..199` | **Survived (#6)** |
| 66 | 1020523 | 7 | $7 \times 145789 = 1020523$ | Rejected |
| 68 | 1020525 | 3 | $3 \times 340175 = 1020525$ | Rejected |
| 70 | 1020527 | 17 | $17 \times 60031 = 1020527$ | Rejected |
| **72** | **1020529** | — | None in `3..199` | **Survived (#7)** |
| 74 | 1020531 | 3 | $3 \times 340177 = 1020531$ | Rejected |
| 76 | 1020533 | 23 | $23 \times 44371 = 1020533$ | Rejected |
| 78 | 1020535 | 5 | $5 \times 204107 = 1020535$ | Rejected |
| 80 | 1020537 | 3 | $3 \times 340179 = 1020537$ | Rejected |
| 82 | 1020539 | 13 | $13 \times 78503 = 1020539$ | Rejected |
| **84** | **1020541** | — | None in `3..199` | **Survived (#8)** |
| 86 | 1020543 | 3 | $3 \times 340181 = 1020543$ | Rejected |
| 88 | 1020545 | 5 | $5 \times 204109 = 1020545$ | Rejected |
| 90 | 1020547 | 11 | $11 \times 92777 = 1020547$ | Rejected |
| 92 | 1020549 | 3 | $3 \times 340183 = 1020549$ | Rejected |
| 94 | 1020551 | 7 | $7 \times 145793 = 1020551$ | Rejected |
| **96** | **1020553** | — | None in `3..199` | **Survived (#9)** |
| 98 | 1020555 | 3 | $3 \times 340185 = 1020555$ | Rejected |
| **100** | **1020557** | — | None in `3..199` | **Survived (#10)** |
| **102** | **1020559** | — | None in `3..199` | **Survived (#11)** |
| 104 | 1020561 | 3 | $3 \times 340187 = 1020561$ | Rejected |
| 106 | 1020563 | 89 | $89 \times 11467 = 1020563$ | Rejected |
| 108 | 1020565 | 5 | $5 \times 204113 = 1020565$ | Rejected |
| 110 | 1020567 | 3 | $3 \times 340189 = 1020567$ | Rejected |
| 112 | 1020569 | 11 | $11 \times 92779 = 1020569$ | Rejected |
| 114 | 1020571 | 37 | $37 \times 27583 = 1020571$ | Rejected |
| 116 | 1020573 | 3 | $3 \times 340191 = 1020573$ | Rejected |
| 118 | 1020575 | 5 | $5 \times 204115 = 1020575$ | Rejected |
| **120** | **1020577** | — | None in `3..199` | **Survived (#12)** |

</details>

> [!IMPORTANT]
> **Sieve Survive Karna = Prime Hona Nahi Hota!**
> Kisi number $N$ ke prime hone ke liye zaroori hai ki $\sqrt{N}$ tak **koi bhi** prime use divide na kare. For `1020463`, $\sqrt{1020463} \approx 1010.18$. Hamara sieve sirf `199` tak check karta hai — isliye `1020463 = 769 × 1327` aur `1020473 = 331 × 3083` dono sieve pass kar gaye, par baad mein Miller-Rabin ne inhe composite prove kiya.

---

## 5. Complete Feature Engineering Mathematics

`build_candidate_dataset` ([main.py](main.py#L70-L116)) har surviving `(p, k)` pair ke liye **exact `11` numerical features** banata hai (koi extra ya imaginary feature nahi hai). Neeche har feature ka 7-step breakdown `X = 1020457` (aur Survivor #1 `k = 6`, #2 `k = 16`, #3 `k = 34`) par diya hai.

### Feature 1: `k` (Candidate Offset)
1. **What is it?** Base odd number `p` aur candidate `p + k` ke beech ki exact doori.
2. **Why needed?** Chhote `k` aksar jaldi prime ban jate hain aur ML ko exact gap value chahiye hoti hai.
3. **Symbols:** $k \in \{2, 4, \dots, 120\}$ jo sieve se bacha ho.
4. **Substitute:** Survivor #1 ke liye $k = 6$.
5. **Solve:** Direct integer value cast to `float64`: `6.0`.
6. **Result:** `6.0` batata hai candidate `p` se `6` steps aage hai.
7. **Code:** `"k": kept_k.astype(np.float64)` ([main.py](main.py#L98)).

### Feature 2: `log_prime` ($\ln p$)
1. **What is it?** Base number $p$ ka natural logarithm ($\log_e p$).
2. **Why needed?** Prime Number Theorem ke hisaab se $p$ badhne par average gap $\ln p$ ke barabar badhta hai. Raw $p$ ki jagah $\ln p$ scale-safe feature hai.
3. **Symbols:** $p =$ `kept_primes` (`1020457`), $e \approx 2.7182818$.
4. **Substitute:** $\ln(1020457)$.
5. **Solve:** $e^{13.835761} \approx 1020457 \implies \ln(1020457) = 13.835761$.
6. **Result:** `13.835761` batata hai ki is number region mein expected average prime gap ~`13.84` hai.
7. **Code:** `log_p = np.log(kept_primes)` ([main.py](main.py#L93)).

### Feature 3: `k_over_log_prime` ($k / \ln p$)
1. **What is it?** Candidate offset $k$ ko local average gap $\ln p$ se divide karne par aane wala normalized ratio.
2. **Why needed?** `k = 12` chhote prime `31` ($\ln 31 \approx 3.43$, ratio `3.49`) par bahut bada gap hai, par `1020457` ($\ln \approx 13.84$, ratio `0.87`) par normal gap hai.
3. **Symbols:** $k =$ offset, $\ln p =$ `log_prime`.
4. **Substitute (`k = 6`, `16`, `34`):** $6 / 13.835761$, $16 / 13.835761$, $34 / 13.835761$.
5. **Solve:**
   - $k = 6: \frac{6}{13.835761} = 0.433659$
   - $k = 16: \frac{16}{13.835761} = 1.156424$
   - $k = 34: \frac{34}{13.835761} = 2.457400$
6. **Result:** `0.43` matlab average gap se aadhe se bhi kam; `2.46` matlab average gap se ~`2.5×` bada.
7. **Code:** `"k_over_log_prime": kept_k / log_p` ([main.py](main.py#L100)).

### Feature 4: `survivor_rank`
1. **What is it?** Sieve pass karne wale candidates ka order (`1` = pehla survivor, `2` = doosra survivor, ...).
2. **Why needed?** Model ka sabse important feature! Jo survivor sabse pehle aata hai (`rank = 1`), uske agla prime hone ka chance sabse zyada hota hai (kyunki usse pehle koi valid odd candidate hi nahi hai).
3. **Symbols:** $\text{alive}_{i, j} \in \{0, 1\}$, $\text{survivor\_rank} = \sum_{m=1}^{j} \text{alive}_{i, m}$.
4. **Substitute:** Surviving positions for `1020457` are `k = 6, 16, 34, 42, ...`.
5. **Solve:**
   - `k = 6`: cumulative survivors = `1`
   - `k = 16`: cumulative survivors = `2`
   - `k = 34`: cumulative survivors = `3`
6. **Result:** `1.0`, `2.0`, `3.0`... up to `12.0`.
7. **Code:** `rank_grid = np.cumsum(alive, axis=1)` ([main.py](main.py#L82-L94)).

### Feature 5: `gap_from_prev_survivor`
1. **What is it?** Current surviving offset $k_r$ aur pichle surviving offset $k_{r-1}$ ke beech ki doori ($k_1 - 0$ for Rank 1).
2. **Why needed?** Agar do survivors bahut door hain (jaise `16` se `34`, gap `18`), toh us beech saare numbers composite the aur agle survivor ka prime hone ka behavior alag ho sakta hai.
3. **Symbols:** $k_r =$ current survivor offset, $k_{r-1} =$ previous survivor offset ($0$ if $r = 1$).
4. **Substitute & Solve:**
   - Rank 1 (`k = 6`): $6 - 0 = 6$
   - Rank 2 (`k = 16`): $16 - 6 = 10$
   - Rank 3 (`k = 34`): $34 - 16 = 18$
5. **Result:** `6.0`, `10.0`, `18.0`.
6. **Code:** `gap_from_prev = kept_k - prev_k` ([main.py](main.py#L89-L91)).

### Feature 6: `total_survivors_120`
1. **What is it?** `p + 2` se `p + 120` window mein total kitne candidates sieve pass kar paye.
2. **Why needed?** Yeh batata hai ki `p` ke aas-paas small primes ki divisibility kitni tight hai (dense region vs sparse region).
3. **Symbols:** $\sum_{j=1}^{60} \text{alive}_{i, j}$.
4. **Substitute & Solve:** `1020457` ke `60` offsets mein `12` alive rows count hui.
5. **Result:** Har survivor row ke liye `12.0`.
6. **Code:** `total_survivors = rank_grid[:, -1][row_idx]` ([main.py](main.py#L95)).

### Features 7, 8, 9: `p_mod_6`, `p_mod_30`, `p_mod_210`
1. **What is it?** Base number `p` ko `6`, `30`, aur `210` (primorials $2\cdot3$, $2\cdot3\cdot5$, $2\cdot3\cdot5\cdot7$) se divide karne par aane wale remainders.
2. **Why needed?** `p mod 210` ek saath `2, 3, 5, 7` ki periodic spacing batata hai.
3. **Symbols:** $p \bmod 6$, $p \bmod 30$, $p \bmod 210$.
4. **Substitute (`p = 1020457`):**
   - $1020457 = 6 \times 170076 + \mathbf{1} \implies$ `p_mod_6 = 1`
   - $1020457 = 30 \times 34015 + \mathbf{7} \implies$ `p_mod_30 = 7`
   - $1020457 = 210 \times 4859 + \mathbf{67} \implies$ `p_mod_210 = 67`
5. **Solve check:** $210 \times 4859 = 1020390$, aur $1020390 + 67 = 1020457$.
6. **Result:** `1.0`, `7.0`, `67.0`.
7. **Code:** `(kept_primes % 6)`, `(kept_primes % 30)`, `(kept_primes % 210)` ([main.py](main.py#L104-L106)).

### Features 10, 11: `cand_mod_6`, `cand_mod_30`
1. **What is it?** Candidate number $C = p + k$ ko `6` aur `30` se divide karne par aane wala remainder.
2. **Why needed?** Candidate `p + k` kis coprime residue class (`1` or `5` mod `6`; `1, 7, 11, 13, 17, 19, 23, 29` mod `30`) mein baitha hai, yeh batata hai.
3. **Symbols:** $(p + k) \bmod 6$, $(p + k) \bmod 30$.
4. **Substitute & Solve (`p = 1020457`, `k = 6, 16, 34`):**
   - `k = 6` (`1020463`): $(1 + 6) \bmod 6 = \mathbf{1}$; $(7 + 6) \bmod 30 = \mathbf{13}$.
   - `k = 16` (`1020473`): $(1 + 16) \bmod 6 = 17 \bmod 6 = \mathbf{5}$; $(7 + 16) \bmod 30 = \mathbf{23}$.
   - `k = 34` (`1020491`): $(1 + 34) \bmod 6 = 35 \bmod 6 = \mathbf{5}$; $(7 + 34) \bmod 30 = 41 \bmod 30 = \mathbf{11}$.
5. **Result:** `cand_mod_6` hamesha `1` ya `5` aata hai (`> 3` primes ke liye).
6. **Code:** `(kept_cands % 6)`, `(kept_cands % 30)` ([main.py](main.py#L107-L108)).

### Complete Feature Table for All 12 Survivors (`X = 1020457`)

| Rank | $k$ | Candidate | `log_prime` | `k_over_log_prime` | `gap_from_prev_survivor` | `total_survivors_120` | `p_mod_6` | `p_mod_30` | `p_mod_210` | `cand_mod_6` | `cand_mod_30` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6 | 1020463 | 13.835761 | 0.433659 | 6 | 12 | 1 | 7 | 67 | 1 | 13 |
| 2 | 16 | 1020473 | 13.835761 | 1.156424 | 10 | 12 | 1 | 7 | 67 | 5 | 23 |
| 3 | 34 | 1020491 | 13.835761 | 2.457400 | 18 | 12 | 1 | 7 | 67 | 5 | 11 |
| 4 | 42 | 1020499 | 13.835761 | 3.035612 | 8 | 12 | 1 | 7 | 67 | 1 | 19 |
| 5 | 60 | 1020517 | 13.835761 | 4.336588 | 18 | 12 | 1 | 7 | 67 | 1 | 7 |
| 6 | 64 | 1020521 | 13.835761 | 4.625694 | 4 | 12 | 1 | 7 | 67 | 5 | 11 |
| 7 | 72 | 1020529 | 13.835761 | 5.203906 | 8 | 12 | 1 | 7 | 67 | 1 | 19 |
| 8 | 84 | 1020541 | 13.835761 | 6.071224 | 12 | 12 | 1 | 7 | 67 | 1 | 1 |
| 9 | 96 | 1020553 | 13.835761 | 6.938541 | 12 | 12 | 1 | 7 | 67 | 1 | 13 |
| 10 | 100 | 1020557 | 13.835761 | 7.227647 | 4 | 12 | 1 | 7 | 67 | 5 | 17 |
| 11 | 102 | 1020559 | 13.835761 | 7.372200 | 2 | 12 | 1 | 7 | 67 | 1 | 19 |
| 12 | 120 | 1020577 | 13.835761 | 8.673177 | 18 | 12 | 1 | 7 | 67 | 1 | 7 |

Yeh poori table `X_cand` DataFrame ke roop mein seedhe `classifier.predict_proba(X_cand)[:, 1]` ko pass hoti hai ([main.py](main.py#L195-L196)).

---

## 6. Machine Learning Mathematics

### Model Architecture (`HistGradientBoostingClassifier`)
[main.py](main.py#L246-L253) mein main classifier configuration:
- `loss = 'log_loss'` (binary classification: `1` = yeh candidate actual next prime hai, `0` = nahi)
- `max_iter = 150` with `early_stopping = 'auto'` (internal `10%` validation split par early stopping lagne se trained model exactly **`n_iter_ = 107` trees** par ruka!)
- `learning_rate = 0.08`, `max_depth = 6`, `max_leaf_nodes = 31`, `min_samples_leaf = 40`, `random_state = 42`
- **Training Rows:** `79,999` primes se total **`972,557` `(p, k)` survivor rows** bani, jinme exactly `79,999` rows positive (`1`) hain (`base_rate = 79999 / 972557 = 0.082256`, yaani `8.23%`).

### Decision Tree, Decision Node aur Gradient Boosting Kya Hai?
- **Decision Tree:** `if ... else ...` rules ka ek flowchart.
- **Decision Node:** Har `if` condition (jaise `survivor_rank <= 1.50`) ek decision node hai; jahan branch khatam hoti hai use **leaf node** kehte hain, jo ek numerical correction value deta hai.
- **Gradient Boosting:** Ek akela tree weak hota hai, isliye model pehle Tree 1 banata hai, uski bachi hui galtiyon (residuals) ko sudharne ke liye Tree 2 banata hai, phir Tree 3... aise **`107` trees** ek ke baad ek add hote hain (`learning_rate = 0.08` ke saath chhote-chhote steps mein).

### Formula 1: Raw Score $F(x)$ (`decision_function`)

1. **What is it?** Sabhi `107` boosted trees ke outputs aur starting bias $F_0$ ka sum (raw log-odds margin).
2. **Why needed?** Har tree probability ke bajaye additive log-odds correction deta hai taaki multiple trees easily add ho sakein.
3. **Symbols:**
   - $F_0$: Initial log-odds baseline (bina kisi tree ke base prediction).
   - $\text{tree}_m(x)$: $m$-th tree ke leaf node se milne wala score (learning rate already included).
   - $M = 107$: Total fitted trees (`clf.n_iter_`).
   $$F(x) = F_0 + \sum_{m=1}^{107} \text{tree}_m(x)$$
4. **Substitute Actual Values (`X = 1020457`, Survivor #1 `k = 6`):**
   - Training positive rate $= 0.0822563 \implies F_0 = \ln\left(\frac{0.0822563}{1 - 0.0822563}\right) = -2.412079$.
   - First 5 trees on `k = 6`: `+0.642444`, `+0.353221`, `+0.247015`, `+0.201200`, `+0.167343` ... aur last 3 trees (#105–#107): `+0.000181`, `+0.000020`, `+0.000053`.
5. **Solve Step-by-Step:**
   $$F(x) = -2.412079 + (0.642444 + 0.353221 + 0.247015 + \dots + 0.000053) = +0.788000$$
6. **Result:** Positive score (`+0.788000`) ka matlab hai base rate (`8.23%`) se probability kaafi upar (`> 50%`) ja chuki hai.
7. **Code:** `classifier.predict_proba(X_cand)` internally `decision_function` compute karke sigmoid lagata hai ([main.py](main.py#L196)).

### Formula 2: Sigmoid Probability $P(k \mid X)$

1. **What is it?** Raw score $F(x) \in (-\infty, +\infty)$ ko `0` se `1` ke beech probability mein convert karne wala formula.
2. **Why needed?** Candidates ko rank karne aur readable `%` scores dikhane ke liye.
3. **Symbols:** $e \approx 2.7182818$, $F(x) =$ raw margin score.
   $$P(k \mid X) = \frac{1}{1 + e^{-F(x)}}$$
4. **Substitute Actual Values (`k = 6, 16, 34` for `X = 1020457`):**
   - `k = 6`: $F(x) = +0.788000$
   - `k = 16`: $F(x) = -1.293609$
   - `k = 34`: $F(x) = -2.667319$
5. **Solve Step-by-Step:**
   - **For `k = 6`:** $e^{-0.788000} = 0.454753 \implies 1 + 0.454753 = 1.454753 \implies \frac{1}{1.454753} = \mathbf{0.687402}$ (`68.74%`).
   - **For `k = 16`:** $e^{+1.293609} = 3.645921 \implies 1 + 3.645921 = 4.645921 \implies \frac{1}{4.645921} = \mathbf{0.215243}$ (`21.52%`).
   - **For `k = 34`:** $e^{+2.667319} = 14.40130 \implies 1 + 14.40130 = 15.40130 \implies \frac{1}{15.40130} = \mathbf{0.064930}$ (`6.49%`).
6. **Result:** Har survivor ko ek clear probability score mil gaya.
7. **Code:** `probs = bundle["classifier"].predict_proba(X_cand)[:, 1]` ([main.py](main.py#L196)).

### Complete ML Score & Ranking Table (`X = 1020457`)

`rank_candidates_by_prime` ([main.py](main.py#L119-L138)) `np.lexsort((-scores, row_idx))` se saare 12 survivors ko descending probability mein sort karta hai:

| ML Rank | Offset $k$ | Candidate | Raw Score $F(x)$ | Probability $P(k \mid X)$ | Percentage |
|---:|---:|---:|---:|---:|---:|
| **1** | **6** | 1020463 | `+0.788000` | `0.687402` | **68.74%** |
| **2** | **16** | 1020473 | `-1.293609` | `0.215243` | **21.52%** |
| **3** | **34** | 1020491 | `-2.667319` | `0.064930` | **6.49%** |
| **4** | **60** | 1020517 | `-3.465400` | `0.030313` | **3.03%** |
| **5** | **42** | 1020499 | `-3.968381` | `0.018553` | **1.86%** |
| 6 | 64 | 1020521 | `-5.203948` | `0.005465` | 0.55% |
| 7 | 72 | 1020529 | `-7.629087` | `0.000486` | 0.05% |
| 8 | 84 | 1020541 | `-7.798848` | `0.000410` | 0.04% |
| 9 | 100 | 1020557 | `-10.927058` | `0.000018` | 0.00% |
| 10 | 102 | 1020559 | `-10.927665` | `0.000018` | 0.00% |
| 11 | 96 | 1020553 | `-10.930635` | `0.000018` | 0.00% |
| 12 | 120 | 1020577 | `-10.930635` | `0.000018` | 0.00% |

Final `ranked_offsets` list: **`[6, 16, 34, 60, 42, 64, 72, 84, 100, 102, 96, 120]`**.
*(Note: `k = 60` ne `k = 42` ko cross kiya kyunki tree splits `cand_mod_30` aur `gap_from_prev_survivor` par non-linear interaction use karte hain.)*

### Interpretable Equation View (`uv run main.py equation`)
Kyunki `HistGradientBoostingClassifier` ke `107` trees ka koi single linear formula nahi hota, [main.py](main.py#L256-L283) ek **Logistic Regression Surrogate**, ek **Depth-3 Tree Surrogate**, aur **Permutation Importances** bhi save karta hai:

$$\begin{aligned}
\text{logit}(P_{\text{surrogate}}) &= +8.269304 + 0.287177 \cdot k - 0.400915 \cdot \text{log\_prime} - 3.687346 \cdot \text{k\_over\_log\_prime} \\
&\quad - 2.180692 \cdot \text{survivor\_rank} + 0.003019 \cdot \text{gap\_from\_prev\_survivor} + 0.003591 \cdot \text{total\_survivors\_120} \\
&\quad - 0.000396 \cdot \text{p\_mod\_6} - 0.000038 \cdot \text{p\_mod\_30} - 0.000013 \cdot \text{p\_mod\_210} \\
&\quad + 0.002788 \cdot \text{cand\_mod\_6} - 0.000051 \cdot \text{cand\_mod\_30}
\end{aligned}$$

**Exact Surrogate Substitution on `X = 1020457, k = 6`:**
- $+8.269304 + (0.287177 \times 6) - (0.400915 \times 13.835761) - (3.687346 \times 0.433659) - (2.180692 \times 1) + (0.003019 \times 6) + (0.003591 \times 12) - (0.000396 \times 1) - (0.000038 \times 7) - (0.000013 \times 67) + (0.002788 \times 1) - (0.000051 \times 13)$
- $= 8.269304 + 1.723065 - 5.546967 - 1.599050 - 2.180692 + 0.018116 + 0.043087 - 0.000396 - 0.000265 - 0.000884 + 0.002788 - 0.000669 = \mathbf{+0.727437}$
- $\sigma(+0.727437) = \frac{1}{1 + e^{-0.727437}} = \mathbf{0.674243}$ (`67.42%`, jo main HGB model ke `68.74%` ke bahut paas hai!).

**Main Model Permutation Importances:** `survivor_rank` (`+0.093327`), `k_over_log_prime` (`+0.003593`), `k` (`+0.000687`), `total_survivors_120` (`+0.000013`).

> [!WARNING]
> **ML Ranking Probability $\neq$ True Mathematical Probability of Primality!**
> Mathematically, `1020463` ek fixed composite number ($769 \times 1327$) hai — iske prime hone ki asli probability `0%` hai, aur `1020491` ke prime hone ki asli probability `100%` hai. ML ka `68.74%` score sirf yeh batata hai ki training data mein aisi features wale `68.74%` candidates aage chalkar prime nikle the. Isliye ML ranking ke baad **Miller-Rabin verification** zaroori hai.

---

## 7. Miller-Rabin Primality Test

### Basic Concepts
- **Primality Testing:** Yeh check karna ki diya gaya integer $n$ prime hai ya composite.
- **Ordinary Division Kyu Expensive Hai?** Agar $n \approx 10^{18}$ ho, toh $\sqrt{n} = 10^9$ tak odd numbers check karne mein karodon divisions lagte hain. Miller-Rabin sirf kuch dozen modular multiplications mein result deta hai.
- **Modular Exponentiation (`a^d mod n`):** Bina $a^d$ ka giant number banaye, har multiply step ke baad `% n` lete rehna (**Repeated Squaring**).
- **Small Manual Example ($3^{13} \bmod 17$):**
  - Exponent $13 = 8 + 4 + 1$.
  - $3^1 \bmod 17 = 3$
  - $3^2 \bmod 17 = 9$
  - $3^4 \bmod 17 = 9^2 \bmod 17 = 81 \bmod 17 = 13$ &nbsp; *(kyunki $81 = 4 \times 17 + 13$)*
  - $3^8 \bmod 17 = 13^2 \bmod 17 = 169 \bmod 17 = 16$ &nbsp; *(kyunki $169 = 9 \times 17 + 16$)*
  - Ab powers jodo: $3^{13} \bmod 17 = (3^8 \times 3^4 \times 3^1) \bmod 17 = (16 \times 13 \times 3) \bmod 17 = (208 \times 3) \bmod 17 = (4 \times 3) \bmod 17 = \mathbf{12}$.
- **Test Base ($a$), $n$, $d$, aur $s$:**
  - $n$: Candidate number jise test kar rahe hain (`is_prime(n)`).
  - $a$: Ek chhota prime base jisse Fermat/Miller-Rabin identity check hoti hai (`MR_BASES_64BIT = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)`).
  - $d, s$: $n - 1$ ka odd part ($d$) aur `2` ki power ($s$).

### Formula: $n - 1 = d \times 2^s$ (7-Step Breakdown)

1. **What is it?** Odd number $n$ se `1` ghatakar ($n - 1$ even hota hai), usse saare `2` ke factors bahar nikalna.
2. **Why needed?** Fermat's Little Theorem ($a^{n-1} \equiv 1 \pmod n$) ko square roots mein tod kar check karne ke liye.
3. **Symbols:** $n =$ odd candidate, $d =$ odd integer, $s \ge 1 =$ `2` se kitni baar divide hua.
4. **Substitute:** `n = 1020473` $\implies n - 1 = 1020472$.
5. **Solve Step-by-Step:**
   - $1020472 \div 2 = 510236$ ($s = 1$)
   - $510236 \div 2 = 255118$ ($s = 2$)
   - $255118 \div 2 = 127559$ ($s = 3$, odd!)
   - Check: $127559 \times 2^3 = 127559 \times 8 = 1020472$.
6. **Result:** $d = 127559, s = 3$.
7. **Code:** `while d % 2 == 0: d //= 2; s += 1` ([main.py](main.py#L49-L53)).

### Squaring Rule & Composite Detection
Har base $a$ (`a < n`) par:
1. $x_0 = a^d \bmod n$ nikalo (`pow(a, d, n)`).
2. **Pass Condition 1:** Agar $x_0 == 1$ ya $x_0 == n - 1$, toh yeh base **pass**!
3. **Squaring Loop ($s - 1$ baar):** $x \leftarrow x^2 \bmod n$.
   - Agar kisi bhi step par $x == n - 1$ aa jaye $\implies$ yeh base **pass**! (Kyunki agla square $1$ banega aur `n - 1` valid square root hai.)
   - Agar loop khatam ho jaye aur kabhi `n - 1` na aaye $\implies$ **$n$ Pakka Composite hai (`return False`)**!
4. Agar saare `12` bases pass ho jayein $\implies$ `return True`.

### Exact Miller-Rabin Calculations for Every Candidate Tested on `X = 1020457`

`find_next_prime_hybrid` ([main.py](main.py#L148-L152)) `ranked_offsets[:5]` (`[6, 16, 34, 60, 42]`) ko ek-ek karke test karta hai:

#### Candidate 1: `k = 6` $\implies$ `n = 1020463`
- $n - 1 = 1020462 = 510231 \times 2^1$ ($d = 510231, s = 1$)
- **Base $a = 2$:** $2^{510231} \bmod 1020463 = 272133$
- Na `1` hai na `1020462` ($n-1$), aur $s - 1 = 0$ squaring steps bache.
- **Verdict:** **COMPOSITE (`False`)** — turant stop! *(Actual factors: $769 \times 1327$.)*

#### Candidate 2: `k = 16` $\implies$ `n = 1020473`
- $n - 1 = 1020472 = 127559 \times 2^3$ ($d = 127559, s = 3$)
- **Base $a = 2$:**
  - $x_0 = 2^{127559} \bmod 1020473 = 703210$ (neither `1` nor `1020472`)
  - Square 1 ($s - 1$ loop step 1): $703210^2 \bmod 1020473 = 436341 \neq 1020472$
  - Square 2 ($s - 1$ loop step 2): $436341^2 \bmod 1020473 = 759252 \neq 1020472$
- **Verdict:** **COMPOSITE (`False`)** — turant stop! *(Actual factors: $331 \times 3083$.)*

#### Candidate 3: `k = 34` $\implies$ `n = 1020491`
- $n - 1 = 1020490 = 510245 \times 2^1$ ($d = 510245, s = 1$)
- Kyunki $s = 1$, har base par sirf $x_0 = a^{510245} \bmod 1020491$ check hota hai:

| Base $a$ | $x_0 = a^{510245} \bmod 1020491$ | Condition Check | Base Result |
|---:|---:|---|---|
| 2 | `1020490` | $x_0 == n - 1$ | PASS |
| 3 | `1` | $x_0 == 1$ | PASS |
| 5 | `1` | $x_0 == 1$ | PASS |
| 7 | `1` | $x_0 == 1$ | PASS |
| 11 | `1` | $x_0 == 1$ | PASS |
| 13 | `1` | $x_0 == 1$ | PASS |
| 17 | `1` | $x_0 == 1$ | PASS |
| 19 | `1020490` | $x_0 == n - 1$ | PASS |
| 23 | `1020490` | $x_0 == n - 1$ | PASS |
| 29 | `1020490` | $x_0 == n - 1$ | PASS |
| 31 | `1020490` | $x_0 == n - 1$ | PASS |
| 37 | `1020490` | $x_0 == n - 1$ | PASS |

- **Verdict:** **CONFIRMED PRIME (`True`)**! Phase 1 yahin `break` hota hai with **`best_found_gap = 34`**.

### Deterministic Proof Check
Sorenson & Webster (2015) ne mathematically prove kiya hai ki **`12` prime bases `(2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)`** kisi bhi integer $n < 3,317,044,064,679,887,385,961,981$ ($\approx 3.317 \times 10^{24}$) par **zero pseudoprimes** dete hain — matlab **100% deterministic proof**. Kyunki Python/NumPy `np.int64` max $2^{63} - 1 \approx 9.22 \times 10^{18}$ hai, har supported input is deterministic range ke andar aata hai.

---

## 8. Smallest Prime Guarantee

### ML Ranking Se Akela "Smallest Prime" Guarantee Kyu Nahi Mil Sakti?
Socho agar kisi number ke liye ML ne `k = 20` ko `k = 12` se upar rank kar diya aur dono `X + 12` aur `X + 20` prime hon — toh ML ke top order mein pehla prime `X + 20` mil jayega, jabki asli **Next Prime** toh `X + 12` tha!

### Mathematical Proof That No Smaller Prime Is Skipped
`find_next_prime_hybrid` ([main.py](main.py#L141-L169)) ke paas **2 cases** hain:

1. **Case A (`best_found_gap` mil gaya in `<= 120`, jaise `34`):**
   - Interval $(\text{base\_odd},\ \text{base\_odd} + \text{best\_found\_gap})$ ko do disjoint sets mein baanto:
     - **Even numbers:** $\text{base\_odd} + \text{odd}$ sab `> 2` even hain $\implies$ sab composite.
     - **Odd numbers rejected by Sieve (`SIEVE_PRIMES` `3..199`):** Har rejected candidate $C \neq q$ ke liye ek divisor $q \in [3, 199]$ mila ($q \mid C$ aur $q < C$) $\implies$ sab composite.
     - **Surviving odd numbers `< best_found_gap`:** Yeh sab `ranked_offsets` mein maujood hain. Phase 2 `for gap in sorted(ranked_offsets):` inhe strictly ascending order mein check karta hai:
       - Jo `checked` set mein hain (`6, 16`), wo Phase 1 mein pehle hi `is_prime() == False` prove ho chuke hain, isliye dobara test nahi hote.
       - Jo `checked` mein nahi hain aur `< best_found_gap` hain, un par `is_prime()` chalaya jata hai — agar koi smaller prime mila toh wahi return hota hai.
       - Jaise hi `gap >= best_found_gap` aata hai (`34 >= 34`), loop `break` hota hai.
   - **Conclusion:** Interval $(\text{base\_odd}, \text{base\_odd} + \text{best\_found\_gap})$ mein koi prime nahi hai $\implies$ $\text{base\_odd} + \text{best\_found\_gap}$ **100% smallest next prime** hai!

2. **Case B (Koi bhi survivor `<= 120` prime nahi nikla):**
   - Phase 1 aur Phase 2 prove kar dete hain ki `(base_odd, base_odd + 120]` mein koi prime nahi hai.
   - Phir Phase 3 (`gap = 122, 124, 126, ...`) strictly ascending order mein har odd candidate ko `is_prime()` se test karta hai; pehla `True` milte hi return kar deta hai.

### Search Boundaries & Assumptions
- ML ranking window: $k \in [2, 120]$ (`MAX_CANDIDATE_OFFSET = 120`).
- Fallback loop: Unbounded ascending search for $k \ge 122$ (Bertrand's postulate ke mutabiq $n$ aur $2n$ ke beech kam se kam ek prime hamesha hota hai).
- Integer boundary: `build_candidate_dataset` `np.int64` use karta hai, isliye supported domain $X \le 2^{63} - 1 - 120 = 9,223,372,036,854,775,687$.

---

## 9. Complete Numerical Walkthrough

Yahan hum `uv run main.py predict 1020457` ka poora calculator-reproducible flow ek saath dekh sakte hain:

1. **Input:** $X = 1020457$ (`is_prime(1020457) == True`). Since $X$ odd hai: `base_odd = 1020457`, `shift = 0`.
2. **Candidate Generation (`k = 2..120`):** `60` even offsets generate hue (`1020459` se `1020577`).
3. **Sieve Filtering (`45` primes `3..199`):** `48` composites reject hue; `12` survivors bache:
   `[6, 16, 34, 42, 60, 64, 72, 84, 96, 100, 102, 120]`.
4. **Feature Calculation (e.g., `k = 34`):**
   - `log_prime` $= \ln(1020457) = 13.835761$
   - `k_over_log_prime` $= 34 / 13.835761 = 2.457400$
   - `survivor_rank` $= 3$ (`6` is #1, `16` is #2, `34` is #3)
   - `gap_from_prev_survivor` $= 34 - 16 = 18$
   - `total_survivors_120` $= 12$
   - `p_mod_6 = 1`, `p_mod_30 = 7`, `p_mod_210 = 67`, `cand_mod_6 = 5`, `cand_mod_30 = 11`.
5. **ML Scoring (`107` trees, $F_0 = -2.412079$):**
   - `k = 6`: $F = +0.788000 \implies \sigma(F) = 0.687402$ (`68.74%`, **`ML Top-1`**)
   - `k = 16`: $F = -1.293609 \implies \sigma(F) = 0.215243$ (`21.52%`)
   - `k = 34`: $F = -2.667319 \implies \sigma(F) = 0.064930$ (`6.49%`)
   - Ranked list: `[6, 16, 34, 60, 42, 64, 72, 84, 100, 102, 96, 120]`.
6. **Miller-Rabin (`find_next_prime_hybrid` Phase 1):**
   - `k = 6` (`1020463`): $2^{510231} \bmod 1020463 = 272133 \implies$ `False` (`769 × 1327`)
   - `k = 16` (`1020473`): $2^{127559} \bmod 1020473 = 703210 \to 436341 \to 759252 \implies$ `False` (`331 × 3083`)
   - `k = 34` (`1020491`): all `12` bases return `1` or `1020490` $\implies$ `True` (`best_found_gap = 34`).
7. **Smallest-Prime Check (Phase 2):** `sorted(ranked_offsets)` mein `34` se chhote sirf `6` aur `16` hain, dono already `checked = {6, 16, 34}` mein `False` hain $\implies$ `break`.
8. **Final Result:**
   - `X = 1020457 (prime=True) | ML Top-1 y_hat = 6 | Hybrid Verified y_hat = 34 -> Next Prime = 1020491`

### Other Verified Single-Input Examples (`main.py` Outputs)

| Input $X$ | `is_input_prime` | `ML Top-1 y_hat` | `Hybrid Verified y_hat` | Final `Next Prime` |
|---:|:---:|---:|---:|---:|
| `31` | `True` | `6` | `6` | `37` |
| `32` | `False` | `5` | `5` | `37` |
| `1020389` | `True` | `12` | `12` | `1020401` |
| `1020431` | `True` | `20` | `20` | `1020451` |
| `1020457` | `True` | `6` | `34` | `1020491` |
| `1299709` | `True` | `4` | `12` | `1299721` |
| `9999991` | `True` | `16` | `28` | `10000019` |

---

## 10. Mathematical Limitations, Accuracy & Discrepancies

### Measured Accuracy Across Project Stages (`20,000` Unseen Test Primes: `1,020,389` to `1,299,709`)

| Stage / Pipeline | MAE | RMSE | R2 Score | Exact Match % | Top-3 Hit % | Top-5 Hit % |
|---|---:|---:|---:|---:|---:|---:|
| 1. Baseline Random Forest (`X = Prime Number`) | `8.6688` | `11.5891` | `-0.00003` | — (stuck at `14.0299`) | — | — |
| 2. Upgraded Regression (`HistGradientBoostingRegressor`) | `7.0643` | `10.0422` | `0.24912` | `6.99%` | — | — |
| 3. **Pure ML Candidate Scorer `(p, k)`** | `4.4582` | `10.3267` | — | **`68.58%`** | **`96.89%`** | **`99.66%`** |
| 4. **Hybrid (ML Ranked + Miller-Rabin)** | **`0.0000`** | **`0.0000`** | — | **`100.00%`** | — | — |

### Known Limitations & Failure Cases
1. **Sieve Filtering Limit (`<= 199`):** `SIEVE_PRIMES` `199` par rukta hai; isliye jin composites ke saare factors `> 199` hon (`1020463 = 769 × 1327`), unhe sieve filter nahi kar pata.
2. **Pure ML Limitations (`31.42%` misses on test set):**
   - ML primes ko factorize nahi kar sakti (`> 199` factors).
   - Training `1,299,709` (`log_prime ≈ 14.08`) tak hai; bahut bade numbers (`X >> 1.3M`, jaise `9999991`) par Pure ML accuracy girti hai.
   - `MAX_CANDIDATE_OFFSET = 120` ke bahar Pure ML Top-1 kabhi predict nahi kar sakti.
   - Model sirf `Prime Number > 2` par train hua hai, isliye non-prime `X` par `ML Top-1` approximation kam reliable ho sakta hai (Hybrid final prime ko phir bhi sahi kar deta hai).
3. **`np.int64` Overflow & Float64 Precision Boundary:**
   - `build_candidate_dataset` inputs ko `np.int64` mein cast karta hai ([main.py](main.py#L75)). Agar $X > 2^{63} - 1 - 120$ (`9,223,372,036,854,775,687`), toh `primes[:, None] + CANDIDATE_OFFSETS[None, :]` overflow/wrap hoga ya `OverflowError` aayega.
   - `np.log(kept_primes)` `float64` (`53`-bit mantissa, `~9 × 10^15`) use karta hai, jiske upar `log_prime` mein negligible rounding hoti hai (`is_prime` phir bhi exact Python `int` par chalta hai).
4. **Miller-Rabin Range:** `12` bases $n < 3.317 \times 10^{24}$ tak **100% deterministic** hain; theoretical `> 3.317 × 10^24` par yeh probabilistic ban jayega (though `np.int64` usse pehle hi limit laga deta hai).
5. **Theoretical Zero-Survivor Edge Case:** Agar kisi extreme number ke aage `2..120` mein saare `60` candidates `<= 199` primes se kat jayein (`ranked_offsets = []`), toh `find_next_prime_hybrid` safe tarike se Phase 3 fallback (`122, 124, ...`) se exact next prime dhoondh leta hai.

### Code vs Earlier Notes — Verified Corrections
- **Tree Count (`107` vs `150`):** `main.py` mein `max_iter = 150` set hai, par `early_stopping = 'auto'` default hone ki wajah se `model.joblib` exactly **`n_iter_ = 107` trees** par stop hua.
- **`X = 1020431` Correction:** Purane multi-class setup mein `1020431` par `ML Top-1 = 12` tha; current `(p, k)` sieve pipeline mein `1020443 = 79 × 12917` pehle hi sieve mein reject ho jata hai, isliye current `ML Top-1` bhi **`20`** hi hai (`Next Prime = 1020451`).

---

## 11. Project Structure, Installation & Run Commands

### Project Files
- [main.py](main.py) — Training, evaluation, candidate feature builder, Miller-Rabin verifier, equation viewer, and CLI.
- `first_100000_prime_numbers_and_differences.xlsx` — Dataset (`100,000` primes from `2` to `1,299,709`).
- [pyproject.toml](pyproject.toml) & `uv.lock` — Dependencies (`numpy>=2.4.6`, `pandas>=3.1.2`, `openpyxl>=3.1.5`, `scikit-learn>=1.9.1`, Python `>=3.11`).
- [.gitignore](.gitignore) — Excludes `.venv/`, `model.joblib`, aur unused local files (`first_1000_prime_numbers_and_differences.xlsx`) from Git.
- `model.joblib` *(auto-generated)* — Saved model bundle (`classifier`, `surrogate_linear`, `tree_rules`, `feature_names`, `importances`).

### Installation

#### Option A: Using `uv` (Recommended)
```bash
git clone <your-repo-url>
cd prime_problem
uv sync
```

#### Option B: Using `venv` + `pip`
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

### Run Commands

*(If using `venv + pip`, replace `uv run main.py` with `python main.py`.)*

```powershell
# 1. Default run (trains model, evaluates on 20k unseen primes, saves model.joblib, runs examples):
uv run main.py

# 2. Explicitly train & evaluate the model:
uv run main.py train

# 3. Predict the next prime for any integer X:
uv run main.py predict 31
uv run main.py predict 32
uv run main.py predict 1020457
uv run main.py predict 9999991

# 4. Inspect model equations, raw surrogate weights, feature importances & tree rules:
uv run main.py equation

# 5. Interactive mode (keep entering integers X; type 'q' to exit):
uv run main.py interactive

# 6. Show CLI help:
uv run main.py --help
```
