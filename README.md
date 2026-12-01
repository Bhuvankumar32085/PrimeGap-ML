# Next Prime Predictor (Hybrid ML + Math) — Mathematical Documentation

This project is a **Supervised Machine Learning + Deterministic Mathematical Verification (Hybrid)** system ([main.py](main.py)) trained on `first_100000_prime_numbers_and_differences.xlsx` (`100,000` primes from `2` to `1,299,709`). Given any integer $X$, it predicts and ranks the most likely gap $\hat{y}$ and mathematically verifies the exact **Next Prime Number**.

This documentation is written in plain English for readers with **no advanced mathematics background** so every formula and number can be reproduced step by step with a basic calculator.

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

### What Problem Does This Project Solve?
For any input integer $X$, the system finds the smallest prime number strictly greater than $X$:

$$\text{Next Prime} = X + \hat{y}$$

- **$X$ (Input):** Any integer (prime or composite, even or odd).
- **$\hat{y}$ (Gap / Difference):** The integer distance from $X$ to the next prime.
- **Example:** For $X = 31$ and $\hat{y} = 6$, $\text{Next Prime} = 31 + 6 = 37$.

### What Is Prime Prediction, and What Is ML's Role?
**Prime prediction** estimates how many steps ahead ($k$) the next prime occurs after $X$. Because prime gaps behave locally pseudo-randomly and ML cannot factor large numbers, **ML acts as a smart candidate ranker** (`HistGradientBoostingClassifier`). After a small-prime sieve eliminates obvious composites, ML scores and sorts the remaining candidates so the most probable gaps are verified first.

### Prediction vs. Mathematical Verification

| Aspect | Pure ML Prediction ($\hat{y}_{\text{ML}}$) | Mathematical Verification ($\hat{y}_{\text{verified}}$) |
|---|---|---|
| **Method** | Scores candidate features using learned prime-gap statistics | Tests primality deterministically via Miller-Rabin |
| **Can it miss?** | Yes — cannot detect prime factors above `199` (`68.58%` exact on test primes) | No (within the supported `int64` domain) — `100.00%` exact |
| **Role** | Ranks surviving gaps so likely primes are checked first | Confirms primality and guarantees the smallest prime $> X$ |

---

## 2. Complete Algorithm Workflow

Calling `predict_single(bundle, input_x)` ([main.py](main.py#L171-L207)) executes the pipeline below:

```mermaid
flowchart TD
    A["Input Integer X"] --> B{"X < 2 or X == 2?"}
    B -- "X < 2" --> C["Return Next Prime = 2"]
    B -- "X == 2" --> D["Return Next Prime = 3"]
    B -- "X > 2" --> E{"Is X even?"}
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

Every mathematical idea used in [main.py](main.py) is introduced below before appearing in formulas. *(Factorials $n!$ are not used anywhere in this codebase.)*

### 3.1 Odd and Even Numbers
1. **Definition:** An **even** number is divisible by `2` with remainder `0` (`..., 0, 2, 4, 6`); an **odd** number leaves remainder `1` (`..., 1, 3, 5, 7`).
2. **Why needed:** Every prime $> 2$ is odd, and subtracting two odd numbers always gives an **even** number. Starting from an odd base, we only test even offsets ($2, 4, 6, \dots$).
3. **Example & Calculation:** $37 - 31 = 6$, and $6 \div 2 = 3$ (remainder `0`), so `6` is even.
4. **Code:** `base_odd` normalization ([main.py](main.py#L192)) and `CANDIDATE_OFFSETS` ([main.py](main.py#L18)).

### 3.2 Prime and Composite Numbers
1. **Definition:** A **prime** ($> 1$) has exactly two positive divisors: `1` and itself (e.g., `2, 3, 5, 7, 11, 37`). A **composite** ($> 1$) has additional divisors (e.g., `15 = 3 × 5`). (`0` and `1` are neither.)
2. **Why needed:** Our goal is to reject composites and identify the next prime.
3. **Example & Calculation:** `33 = 3 × 11` (composite). For `37`, dividing by `2, 3, 4, 5, 6` (up to $\sqrt{37} \approx 6.08$) never gives remainder `0`, so `37` is prime.
4. **Code:** `_generate_small_primes(199)` ([main.py](main.py#L22-L29)) and `is_prime(n)` ([main.py](main.py#L35-L67)).

### 3.3 Factors and Multiples
1. **Definition:** If $A = B \times C$ for integers $A, B, C$, then $B$ and $C$ are **factors** of $A$, and $A$ is a **multiple** of $B$ and $C$.
2. **Why needed:** Any candidate that is a non-trivial multiple of a small prime `q` is composite and discarded before ML runs.
3. **Example & Calculation:** $35 = 5 \times 7$, so `5` is a factor of `35` and `35` is a multiple of `5`.
4. **Code:** Small-prime elimination in `build_candidate_dataset` ([main.py](main.py#L79-L80)).

### 3.4 Divisibility, Division, and Remainder
1. **Definition:** Dividing integer $A$ by $B > 0$ gives a quotient $Q$ and remainder $R$:

$$A = B \times Q + R, \qquad 0 \le R < B$$

If $R = 0$, we say $A$ is **divisible** by $B$.

2. **Why needed:** $R = 0$ proves a candidate is composite; non-zero remainders encode cyclic prime patterns.
3. **Example & Calculation:** $31 = 6 \times 5 + 1$, so $Q = 5$ and remainder $R = 1$.
4. **Code:** `candidates % q != 0` ([main.py](main.py#L80)) and `if n % p == 0` ([main.py](main.py#L46)).

### 3.5 Modulo Arithmetic ($\bmod$)
1. **Definition:** $A \bmod B$ (written `` `A % B` `` in Python) returns the remainder $R$ after dividing $A$ by $B$. Congruence $A \equiv R \pmod B$ means $A$ and $R$ share the same remainder modulo $B$.
2. **Why needed:**
   - Modulo `6`, `30`, and `210` capture divisibility alignment with `2, 3, 5, 7`.
   - Miller-Rabin reduces every intermediate product modulo $n$ so numbers stay small.
3. **Example & Calculation:** $(31 + 6) \bmod 6$: since $31 \bmod 6 = 1$ and $6 \bmod 6 = 0$, $(1 + 0) \bmod 6 = 1$. Check: $37 = 6 \times 6 + 1$.
4. **Code:** `p_mod_6`, `p_mod_30`, `p_mod_210`, `cand_mod_6`, `cand_mod_30` ([main.py](main.py#L104-L108)) and `pow(a, d, n)` ([main.py](main.py#L58)).

### 3.6 Exponents and Powers ($a^b$)
1. **Definition:** $a^b$ multiplies base $a$ by itself $b$ times (e.g., $2^3 = 2 \times 2 \times 2 = 8$).
2. **Why needed:** Miller-Rabin decomposes $n - 1$ into $d \times 2^s$ and evaluates modular powers $a^d \bmod n$.
3. **Example & Calculation:** Factor `24`: $24 \div 2 = 12 \to 12 \div 2 = 6 \to 6 \div 2 = 3$ (odd). Three divisions by `2` give $d = 3, s = 3$, and $3 \times 2^3 = 24$.
4. **Code:** `while d % 2 == 0: d //= 2; s += 1` ([main.py](main.py#L51-L53)).

### 3.7 Natural Logarithm ($\ln x$)
1. **Definition:** $\ln(x)$ (log base $e$, where $e \approx 2.7182818$) answers: *"To what power must $e$ be raised to get $x$?"* If $e^y = x$, then $\ln(x) = y$.
2. **Why needed:** By the **Prime Number Theorem**, the average gap between primes near $X$ grows roughly like $\ln(X)$. Passing $\ln(X)$ instead of raw $X$ gives tree models a scale-invariant signal.
3. **Example & Calculation:** $e^{3.433987} \approx 31 \implies \ln(31) \approx 3.433987$, whereas $e^{13.815511} \approx 10^6 \implies \ln(10^6) \approx 13.815511$. While $X$ grew by `32,258×`, $\ln(X)$ grew by only ~`4×`.
4. **Code:** `log_p = np.log(kept_primes)` ([main.py](main.py#L93)).

### 3.8 Probability, Logit, and Sigmoid ($\sigma$)
1. **Definition:**
   - **Probability $P$:** Likelihood in $[0, 1]$ (`0%` to `100%`).
   - **Logit ($z$):** Log-odds $\ln\big(P / (1 - P)\big) \in (-\infty, +\infty)$.
   - **Sigmoid:** Maps any logit $z$ back into $(0, 1)$:

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

2. **Why needed:** Gradient boosted trees add corrections in logit space and apply sigmoid to produce ranking probabilities.
3. **Example & Calculation:** For $z = 0$, $\sigma(0) = \frac{1}{1 + e^0} = \frac{1}{1 + 1} = 0.50$ (`50%`).
4. **Code:** `classifier.predict_proba(X_cand)[:, 1]` ([main.py](main.py#L196)).

---

## 4. Sieve Filtering – Complete Mathematics

### Input Normalization
`predict_single` ([main.py](main.py#L171-L194)) handles every integer $X$:
- If $X < 2$: returns `Next Prime = 2`.
- If $X = 2$: returns `Next Prime = 3`.
- If $X > 2$ and even (`` `X % 2 == 0` ``, e.g., `32`), it shifts back by `1` to an odd base $B = X - 1$ (`31`) with $\text{shift} = 1$, so adding even offsets $k = 2, 4, 6, \dots$ produces odd candidates `X + 1, X + 3, X + 5, ...`.
- If $X > 2$ and odd (e.g., `1020457`), $B = X$ and $\text{shift} = 0$.

### Candidate Generation ($k = 2, 4, 6, \dots, 120$)
Because $B$ is always **odd**, adding an even offset $k$ guarantees an odd candidate $C = B + k$. `CANDIDATE_OFFSETS = np.arange(2, 122, 2)` ([main.py](main.py#L17-L18)) generates:

$$\text{Total Offsets} = \frac{120 - 2}{2} + 1 = 60$$

**Why `120`?** Across all `100,000` primes in `first_100000_prime_numbers_and_differences.xlsx`, the maximum prime gap is `114` (`114` in training, `106` in testing), so `120` covers `100%` of the dataset. *(Larger gaps $> 120$ on bigger inputs are handled by Phase 3 fallback.)*

### Small-Prime Elimination (`SIEVE_PRIMES`, `3..199`)
`_generate_small_primes(199)` ([main.py](main.py#L22-L32)) builds all **`45` odd primes** from `3` to `199`:
`3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199`.

For each candidate $C = B + k$ and every prime $q$ in `SIEVE_PRIMES` ([main.py](main.py#L79-L80)):

$$\text{alive}(C) = \bigwedge_{q \in Q} \big((C = q) \lor (C \bmod q \neq 0)\big)$$

- If $C \neq q$ and $C \bmod q = 0$, then $C$ is a composite multiple of $q$ and is **rejected**.
- If $C = q$ (e.g., `3 + 2 = 5`), it is kept alive so small primes are never wrongly rejected.
- Candidates passing all `45` checks are **survivors**.

### Complete 60-Candidate Sieve Table (`X = 1020457`)
Out of `60` candidates after `1020457`, **`48` are rejected** and **`12` survive**: **`6, 16, 34, 42, 60, 64, 72, 84, 96, 100, 102, 120`**.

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
> **Why Surviving the Sieve Does NOT Guarantee Primality:**
> A number $N$ can have prime factors between `200` and $\sqrt{N}$. For `1020463`, $\sqrt{1020463} \approx 1010.18$. Since our sieve stops at `199`, `1020463 = 769 × 1327` and `1020473 = 331 × 3083` both survive the sieve even though both are composite.

---

## 5. Complete Feature Engineering Mathematics

`build_candidate_dataset` ([main.py](main.py#L70-L116)) constructs **exactly `11` features** per surviving `(p, k)` pair (no unused or imaginary features). Each feature is broken down below using `p = 1020457` (and survivors `k = 6, 16, 34`).

### 1. `k` ($f_1$)
1. **What:** Candidate integer offset $k$ added to `base_odd` ($p$).
2. **Why:** Smaller offsets hit primes more often.
3. **Symbols:** $k \in \{2, 4, \dots, 120\}$ surviving the sieve.
4. **Substitute & Solve:** Survivor #1 has $k = 6 \implies$ `6.0` (`float64`).
5. **Meaning & Code:** Candidate sits `6` units above `p`; `"k": kept_k.astype(np.float64)` ([main.py](main.py#L98)).

### 2. `log_prime` ($f_2 = \ln p$)
1. **What:** Natural logarithm of the base odd number $p$.
2. **Why:** Encodes the Prime Number Theorem average-gap scale ($\approx \ln p$) without raw-number tree extrapolation bugs.
3. **Symbols:** $p = 1020457$, $e \approx 2.7182818$.
4. **Substitute & Solve:** $e^{13.835761} \approx 1020457 \implies \ln(1020457) = \mathbf{13.835761}$.
5. **Meaning & Code:** Expected average prime gap near `1020457` is ~`13.84`; `log_p = np.log(kept_primes)` ([main.py](main.py#L93)).

### 3. `k_over_log_prime` ($f_3 = k / \ln p$)
1. **What:** Candidate offset divided by local average gap scale $\ln p$.
2. **Why:** Normalizes gaps across scales (`k = 12` is large near `31`, ordinary near `1020457`).
3. **Symbols:** $k =$ offset, $\ln p =$ `log_prime`.
4. **Substitute & Solve:**
   - $k = 6$: $6 / 13.835761 = \mathbf{0.433659}$
   - $k = 16$: $16 / 13.835761 = \mathbf{1.156424}$
   - $k = 34$: $34 / 13.835761 = \mathbf{2.457400}$
5. **Meaning & Code:** Ratio `< 1` is shorter than average; `2.46` is ~`2.5×` longer; `kept_k / log_p` ([main.py](main.py#L100)).

### 4. `survivor_rank` ($f_4$)
1. **What:** Ordinal position (`1, 2, 3, ...`) of this candidate among all survivors for $p$.
2. **Why:** Strongest feature in the model — earlier survivors have far fewer competing candidates before them.
3. **Symbols:** $\text{alive}_{i, j} \in \{0, 1\}$, $f_4 = \sum_{m=1}^{j} \text{alive}_{i, m}$.
4. **Substitute & Solve:** Survivors begin at `k = 6, 16, 34`, giving ranks `1.0`, `2.0`, `3.0`.
5. **Meaning & Code:** Rank `1` is the first valid odd candidate; `rank_grid = np.cumsum(alive, axis=1)` ([main.py](main.py#L82-L94)).

### 5. `gap_from_prev_survivor` ($f_5$)
1. **What:** Distance from the preceding surviving offset $k_{r-1}$ to $k_r$ ($k_0 = 0$ for Rank 1).
2. **Why:** Measures local stretches of composite numbers immediately before $k_r$.
3. **Symbols:** $f_5 = k_r - k_{r-1}$.
4. **Substitute & Solve:** Rank 1 (`k = 6`): $6 - 0 = \mathbf{6}$; Rank 2 (`k = 16`): $16 - 6 = \mathbf{10}$; Rank 3 (`k = 34`): $34 - 16 = \mathbf{18}$.
5. **Meaning & Code:** `6.0, 10.0, 18.0`; `gap_from_prev = kept_k - prev_k` ([main.py](main.py#L89-L91)).

### 6. `total_survivors_120` ($f_6$)
1. **What:** Total surviving candidates in `[p + 2, p + 120]`: $f_6 = \sum_{j=1}^{60} \text{alive}_{i, j}$.
2. **Why:** Captures local survivor density around $p$.
3. **Substitute & Solve:** Out of `60` offsets after `1020457`, `12` survive $\implies$ `12.0` on every row.
4. **Code:** `total_survivors = rank_grid[:, -1][row_idx]` ([main.py](main.py#L95)).

### 7–9. `p_mod_6` ($f_7$), `p_mod_30` ($f_8$), `p_mod_210` ($f_9$)
1. **What:** Remainders of $p$ modulo the primorials $6$, $30$, and $210$.
2. **Why:** Encodes alignment with prime cycles `2, 3, 5, 7`.
3. **Substitute & Solve (`p = 1020457`):**
   - $1020457 = 6 \times 170076 + \mathbf{1} \implies f_7 = 1$
   - $1020457 = 30 \times 34015 + \mathbf{7} \implies f_8 = 7$
   - $1020457 = 210 \times 4859 + \mathbf{67} \implies f_9 = 67$
4. **Code:** `(kept_primes % 6)`, `(kept_primes % 30)`, `(kept_primes % 210)` ([main.py](main.py#L104-L106)).

### 10–11. `cand_mod_6` ($f_{10}$), `cand_mod_30` ($f_{11}$)
1. **What:** Remainders of candidate $C = p + k$ modulo `6` and `30`.
2. **Why:** Identifies which coprime residue class (`1` or `5` mod `6`; `1, 7, 11, 13, 17, 19, 23, 29` mod `30`) $C$ belongs to.
3. **Substitute & Solve:**
   - `k = 6` (`1020463`): $(1 + 6) \bmod 6 = \mathbf{1}$; $(7 + 6) \bmod 30 = \mathbf{13}$.
   - `k = 16` (`1020473`): $(1 + 16) \bmod 6 = \mathbf{5}$; $(7 + 16) \bmod 30 = \mathbf{23}$.
   - `k = 34` (`1020491`): $(1 + 34) \bmod 6 = \mathbf{5}$; $(7 + 34) \bmod 30 = \mathbf{11}$.
4. **Code:** `(kept_cands % 6)`, `(kept_cands % 30)` ([main.py](main.py#L107-L108)).

### Complete Numerical Feature Table (`X = 1020457`, All 12 Survivors)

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

---

## 6. Machine Learning Mathematics

### Model Architecture (`HistGradientBoostingClassifier`)
- **Dataset split:** `99,999` primes (`> 2`) split sequentially `80:20` (`79,999` train primes `3..1,020,379` $\to$ `972,557` `(p, k)` candidate rows with `79,999` positives, `base_rate = 0.082256`; `20,000` test primes `1,020,389..1,299,709` $\to$ `246,834` candidate rows).
- **Hyperparameters ([main.py](main.py#L246-L253)):** `loss='log_loss'`, `max_iter=150`, `early_stopping='auto'` (stopped at **`n_iter_ = 107` trees**), `learning_rate=0.08`, `max_depth=6`, `max_leaf_nodes=31`, `min_samples_leaf=40`, `random_state=42`.

### How Gradient Boosted Decision Trees Work
A **decision tree** is a sequence of `if ... else ...` splits (**decision nodes**) ending in **leaf nodes** that output numerical adjustments. Rather than trusting one tree, **gradient boosting** trains `107` trees sequentially — each new tree corrects the residual errors of the previous trees using small steps (`learning_rate = 0.08`).

### Formula 1: Raw Score $F(x)$ (`decision_function`)
1. **What:** Sum of the initial log-odds baseline $F_0$ and all `107` tree outputs for feature vector $x$.
2. **Why:** Adding adjustments in log-odds space lets many trees refine predictions smoothly.
3. **Equation & Symbols:**

$$F(x) = F_0 + \sum_{m=1}^{107} T_m(x)$$

where $F_0$ is the baseline log-odds before any trees and $T_m(x)$ is the $m$-th tree's leaf output.

4. **Substitute actual values (`X = 1020457`, `k = 6`):**
   - Training positive rate $= 0.0822563 \implies F_0 = \ln(0.0822563 / 0.9177437) = -2.412079$.
   - First 5 trees on `k = 6`: `+0.642444`, `+0.353221`, `+0.247015`, `+0.201200`, `+0.167343`, ..., final 3 trees (#105–#107): `+0.000181`, `+0.000020`, `+0.000053`.
5. **Solve:** $F(x) = -2.412079 + (0.642444 + 0.353221 + \dots + 0.000053) = \mathbf{+0.788000}$.
6. **Meaning & Code:** Positive $F(x)$ pushes the probability above `50%`; evaluated inside `classifier.predict_proba` ([main.py](main.py#L196)).

### Formula 2: Sigmoid Probability $P(k \mid X)$
1. **What & Why:** Maps raw score $F(x)$ into a probability in $(0, 1)$ for ranking.
2. **Equation:**

$$P(k \mid X) = \frac{1}{1 + e^{-F(x)}}$$

3. **Substitute & Solve (`X = 1020457`):**
   - `k = 6` ($F = +0.788000$): $e^{-0.788000} = 0.454753 \implies 1 / 1.454753 = \mathbf{0.687402}$ (`68.74%`).
   - `k = 16` ($F = -1.293609$): $e^{+1.293609} = 3.645921 \implies 1 / 4.645921 = \mathbf{0.215243}$ (`21.52%`).
   - `k = 34` ($F = -2.667319$): $e^{+2.667319} = 14.40130 \implies 1 / 15.40130 = \mathbf{0.064930}$ (`6.49%`).

### Complete ML Ranking Table (`X = 1020457`)

`rank_candidates_by_prime` ([main.py](main.py#L119-L138)) sorts candidates descending by probability via `np.lexsort((-scores, row_idx))`:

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

Ranked list: **`[6, 16, 34, 60, 42, 64, 72, 84, 100, 102, 96, 120]`**.

### Interpretable Surrogate Equation (`uv run main.py equation`)
To display an explicit algebraic formula alongside the `107` trees, `train_and_save` ([main.py](main.py#L256-L283)) fits a `LogisticRegression` surrogate in raw feature units:

$$\text{logit}(P) = b + \sum_{i=1}^{11} w_i f_i$$

| Term | Python Feature | Weight ($w_i$) | Value (`X=1020457, k=6`) | Contribution ($w_i f_i$) |
|---|---|---:|---:|---:|
| Intercept $b$ | — | `+8.269304` | `1` | `+8.269304` |
| $f_1$ | `k` | `+0.287177` | `6.000000` | `+1.723065` |
| $f_2$ | `log_prime` | `-0.400915` | `13.835761` | `-5.546967` |
| $f_3$ | `k_over_log_prime` | `-3.687346` | `0.433659` | `-1.599050` |
| $f_4$ | `survivor_rank` | `-2.180692` | `1.000000` | `-2.180692` |
| $f_5$ | `gap_from_prev_survivor` | `+0.003019` | `6.000000` | `+0.018116` |
| $f_6$ | `total_survivors_120` | `+0.003591` | `12.000000` | `+0.043087` |
| $f_7$ | `p_mod_6` | `-0.000396` | `1.000000` | `-0.000396` |
| $f_8$ | `p_mod_30` | `-0.000038` | `7.000000` | `-0.000265` |
| $f_9$ | `p_mod_210` | `-0.000013` | `67.000000` | `-0.000884` |
| $f_{10}$ | `cand_mod_6` | `+0.002788` | `1.000000` | `+0.002788` |
| $f_{11}$ | `cand_mod_30` | `-0.000051` | `13.000000` | `-0.000669` |

Sum $= \mathbf{+0.727437}$, giving $\sigma(+0.727437) = \mathbf{0.674243}$ (`67.42%`, closely tracking the HGB model's `68.74%`).

**Main Model Permutation Importances:** `survivor_rank` (`+0.093327`), `k_over_log_prime` (`+0.003593`), `k` (`+0.000687`), `total_survivors_120` (`+0.000013`).

> [!WARNING]
> **ML Ranking Probability $\neq$ Mathematical Probability of Primality:**
> Mathematically, `1020463` is deterministically composite (`0%` prime), and `1020491` is deterministically prime (`100%`). The ML score (`68.74%`) only reflects how often training candidates with similar features were the next prime. Verification is still mandatory.

---

## 7. Miller-Rabin Primality Test

### Why Modular Exponentiation?
Testing all divisors up to $\sqrt{n}$ for large numbers is too slow. Instead, Miller-Rabin computes modular powers ($a^d \bmod n$) by **Repeated Squaring**, reducing `% n` at every step so integers never blow up.

**Manual Example ($3^{13} \bmod 17$):**
- Write exponent $13 = 8 + 4 + 1$.
- $3^1 \bmod 17 = 3$; &nbsp; $3^2 \bmod 17 = 9$; &nbsp; $3^4 \bmod 17 = 81 \bmod 17 = 13$ ($81 = 4 \times 17 + 13$); &nbsp; $3^8 \bmod 17 = 169 \bmod 17 = 16$ ($169 = 9 \times 17 + 16$).
- Combine: $3^{13} \bmod 17 = (16 \times 13 \times 3) \bmod 17 = (208 \times 3) \bmod 17 = (4 \times 3) \bmod 17 = \mathbf{12}$.

### Formula: $n - 1 = d \times 2^s$
1. **What & Why:** Factor every power of `2` out of $n - 1$ until an odd integer $d$ remains, allowing Fermat's theorem ($a^{n-1} \equiv 1 \pmod n$) and the square-root check ($x^2 \equiv 1 \pmod n \implies x \in \{1, n - 1\}$) to be tested together.
2. **Symbols:** $n =$ odd candidate, $d =$ odd quotient, $s \ge 1 =$ division count, $a \in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37) =$ test base.
3. **Example (`n = 1020473`):** $1020472 \div 2 = 510236 \to 255118 \to 127559$ (odd) $\implies d = 127559, s = 3$ ($127559 \times 2^3 = 1020472$).
4. **Code:** `is_prime(n)` ([main.py](main.py#L49-L67)).

### Decision Rule for Each Base $a$ (`a < n`)
1. Compute $x_0 = a^d \bmod n$. If $x_0 = 1$ or $x_0 = n - 1$, base $a$ **passes**.
2. Otherwise square $x \leftarrow x^2 \bmod n$ up to $s - 1$ times: if $x = n - 1$ appears, base $a$ **passes**.
3. If the loop ends without hitting $n - 1$, $n$ is **definitely composite (`return False`)**.
4. If all `12` bases pass, `is_prime(n)` returns `True`.

### Exact Traces for Candidates Tested on `X = 1020457`

`find_next_prime_hybrid` ([main.py](main.py#L148-L152)) tests `ranked_offsets[:5]` (`[6, 16, 34, 60, 42]`):

1. **`k = 6` $\implies$ `n = 1020463`:**
   - $n - 1 = 1020462 = 510231 \times 2^1$ ($d = 510231, s = 1$).
   - Base $a = 2$: $x_0 = 2^{510231} \bmod 1020463 = 272133 \notin \{1, 1020462\}$; $s - 1 = 0$ squarings left.
   - **Verdict:** **COMPOSITE (`False`)** ($1020463 = 769 \times 1327$).

2. **`k = 16` $\implies$ `n = 1020473`:**
   - $n - 1 = 1020472 = 127559 \times 2^3$ ($d = 127559, s = 3$).
   - Base $a = 2$: $x_0 = 703210 \to x_1 = 703210^2 \bmod 1020473 = 436341 \to x_2 = 436341^2 \bmod 1020473 = 759252$. Never hit `1020472`.
   - **Verdict:** **COMPOSITE (`False`)** ($1020473 = 331 \times 3083$).

3. **`k = 34` $\implies$ `n = 1020491`:**
   - $n - 1 = 1020490 = 510245 \times 2^1$ ($d = 510245, s = 1$).
   - Every base in `MR_BASES_64BIT` gives $x_0 = a^{510245} \bmod 1020491$:

| Base $a$ | $2$ | $3$ | $5$ | $7$ | $11$ | $13$ | $17$ | $19$ | $23$ | $29$ | $31$ | $37$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **$x_0$** | `1020490` | `1` | `1` | `1` | `1` | `1` | `1` | `1020490` | `1020490` | `1020490` | `1020490` | `1020490` |
| **Status** | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS |

   - **Verdict:** **CONFIRMED PRIME (`True`)** $\implies$ `best_found_gap = 34`.

### Deterministic Guarantee
Sorenson & Webster (2015) proved that these **`12` prime bases (`2..37`)** have **zero pseudoprimes** for all $n < 3.317 \times 10^{24}$. Because `np.int64` max is $\approx 9.22 \times 10^{18}$, Miller-Rabin here is **100% deterministic** across the entire supported integer domain.

---

## 8. Smallest Prime Guarantee

### Why Ranking Alone Can Skip the Next Prime
If ML ranks `k = 20` above `k = 12` and both `X + 12` and `X + 20` are prime, stopping at the first prime in ML order would return `X + 20` instead of the true next prime `X + 12`.

### Proof That No Smaller Candidate Is Skipped
`find_next_prime_hybrid` ([main.py](main.py#L141-L169)) checks every integer in `(base_odd, base_odd + best_found_gap)`:
1. **Even integers:** All even values $> 2$ are composite.
2. **Sieve-rejected odd integers:** Every rejected value $C \neq q$ had an explicit divisor $q \in [3, 199]$ with $q < C$, so all are composite.
3. **Surviving odd integers `< best_found_gap`:** Phase 2 iterates over `sorted(ranked_offsets)` in **strictly ascending order**:
   - Already-tested offsets in `checked` (`6, 16`) were proven composite in Phase 1 and are skipped.
   - Any untested survivor `< best_found_gap` is tested via `is_prime()`, returning the smallest prime if found.
   - Once `gap >= best_found_gap`, the loop breaks.
4. **Fallback (`gap > 120`):** If no survivor `<= 120` was prime, Phase 3 scans `122, 124, ...` in ascending order until `is_prime()` returns `True`.

**Boundaries:** ML ranking covers $k \in [2, 120]$ (`MAX_CANDIDATE_OFFSET = 120`); fallback is unbounded (Bertrand's postulate guarantees a prime in $(n, 2n)$); `np.int64` limits inputs to $X \le 9,223,372,036,854,775,687$.

---

## 9. Complete Numerical Walkthrough

### Small Calculator Walkthrough (`X = 31` and `X = 32`)
1. **Input normalization:** For $X = 31$ (odd), $B = 31, \text{shift} = 0$. For $X = 32$ (even), $B = 31, \text{shift} = 1$.
2. **Sieve (`k = 2..120`):** `31 + 2 = 33` (`3 × 11`, rejected), `31 + 4 = 35` (`5 × 7`, rejected), `31 + 6 = 37` (survives #1). Out of `60` offsets, `25` survive (`k = 6, 10, 12, 16, 22, ...`).
3. **Features for `k = 6`:** `log_prime = ln(31) = 3.433987`, `k_over_log_prime = 6 / 3.433987 = 1.747240`, `survivor_rank = 1`, `gap_from_prev_survivor = 6`, `total_survivors_120 = 25`, `p_mod_6 = 1`, `p_mod_30 = 1`, `p_mod_210 = 31`, `cand_mod_6 = 1`, `cand_mod_30 = 7`.
4. **ML Scoring:** `k = 6` gets $F = +7.222198 \implies \sigma(F) = \mathbf{0.999270}$ (`99.93%`, Rank #1), ahead of `k = 16` (`0.16%`) and `k = 12` (`0.04%`).
5. **Verification:** `is_prime(37)` matches `37` directly in `SIEVE_PRIMES` and returns `True` immediately (`best_found_gap = 6`); no smaller survivor `< 6` exists.
6. **Result:** For `X = 31`: `y_hat = 6 -> Next Prime = 37`. For `X = 32`: `y_hat = 6 - 1 = 5 -> Next Prime = 37`.

### Summary Trace for `X = 1020457` (Connecting Sections 4–8)
- `60` offsets $\xrightarrow{\text{Sieve}}$ `12` survivors (`6, 16, 34, ...`) $\xrightarrow{\text{ML}}$ Top-5 `[6, 16, 34, 60, 42]` (`k = 6` at `68.74%`) $\xrightarrow{\text{Miller-Rabin}}$ `1020463` (`False`), `1020473` (`False`), `1020491` (`True`) $\xrightarrow{\text{Ascending Check}}$ `34` confirmed smallest $\implies$ **`Next Prime = 1020491`**.

### Verified Multi-Input Results (`main.py`)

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

### Benchmark Evolution (`20,000` Unseen Test Primes: `1,020,389` to `1,299,709`)

| Stage / Pipeline | MAE | RMSE | R2 Score | Exact Match % | Top-3 Hit % | Top-5 Hit % |
|---|---:|---:|---:|---:|---:|---:|
| 1. Baseline Random Forest (`X = Prime Number`) | `8.6688` | `11.5891` | `-0.00003` | — (constant `14.0299`) | — | — |
| 2. Feature-Engineered Regression (`HistGradientBoostingRegressor`) | `7.0643` | `10.0422` | `0.24912` | `6.99%` | — | — |
| 3. **Pure ML Candidate Scorer `(p, k)`** | `4.4582` | `10.3267` | — | **`68.58%`** | **`96.89%`** | **`99.66%`** |
| 4. **Hybrid (ML Ranked + Miller-Rabin)** | **`0.0000`** | **`0.0000`** | — | **`100.00%`** | — | — |

### Known Mathematical & Engineering Limitations
1. **Sieve Limit (`<= 199`):** Composites whose prime factors are all `> 199` (like `769 × 1327`) pass the sieve.
2. **Pure ML Limits (`31.42%` misses):** ML cannot factor large composites, was only trained up to `1,299,709` (`log_prime ≈ 14.08`, so accuracy drops at scales like `9,999,991`), never ranks `> 120` in Top-1, and is uncalibrated for non-prime inputs.
3. **`np.int64` Overflow & `float64` Precision:** `build_candidate_dataset` casts to `np.int64` ([main.py](main.py#L75)), so $X > 2^{63} - 1 - 120$ (`9,223,372,036,854,775,687`) overflows; above $2^{53}$ ($9 \times 10^{15}$), `np.log` rounds `log_prime` slightly while `is_prime` keeps exact Python `int`.
4. **Miller-Rabin Domain:** Deterministic up to $3.317 \times 10^{24}$ (well beyond `np.int64`).
5. **Zero-Survivor Edge Case:** If all `60` candidates in `2..120` are divisible by primes `<= 199` (`ranked_offsets = []`), Phase 3 fallback (`gap = 122, 124, ...`) still finds the exact prime.

### Code vs. Earlier Documentation Discrepancies Corrected
- **Actual Tree Count (`107` vs `150`):** `max_iter = 150` is configured, but `early_stopping = 'auto'` halted training at **`n_iter_ = 107` trees**.
- **`X = 1020431` Correction:** Earlier notes cited `ML Top-1 = 12` from the legacy multi-class model and misstated `1020443`'s factorization. In reality, `1020443 = 79 × 12917` is filtered by `79` in the sieve, so the current model predicts **`ML Top-1 = 20`**, matching `Hybrid = 20 -> 1020451`.

---

## 11. Project Structure, Installation & Run Commands

### Files
- [main.py](main.py) — Training, evaluation, candidate features, Miller-Rabin verifier, equation viewer, and CLI.
- `first_100000_prime_numbers_and_differences.xlsx` — Dataset (`100,000` primes from `2` to `1,299,709`).
- [pyproject.toml](pyproject.toml) & `uv.lock` — Dependencies (`numpy>=2.4.6`, `pandas>=3.1.2`, `openpyxl>=3.1.5`, `scikit-learn>=1.9.1`, Python `>=3.11`).
- [.gitignore](.gitignore) — Excludes `.venv/`, `model.joblib`, and `first_1000_prime_numbers_and_differences.xlsx`.
- `model.joblib` *(auto-generated)* — Saved model bundle created on first training run.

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
# 1. Default run (train, evaluate on 20k unseen primes, save model.joblib, show examples):
uv run main.py

# 2. Explicitly train & evaluate:
uv run main.py train

# 3. Predict the next prime for any integer X:
uv run main.py predict 31
uv run main.py predict 32
uv run main.py predict 1020457
uv run main.py predict 9999991

# 4. Inspect model equations, raw surrogate weights, feature importances & tree rules:
uv run main.py equation

# 5. Start interactive mode (enter integers repeatedly; type 'q' to quit):
uv run main.py interactive

# 6. Show CLI help:
uv run main.py --help
```
