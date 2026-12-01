import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

MODEL_PATH = Path("model.joblib")
DATA_PATH = Path("first_100000_prime_numbers_and_differences.xlsx")
MAX_CANDIDATE_OFFSET = 120
CANDIDATE_OFFSETS = np.arange(2, MAX_CANDIDATE_OFFSET + 2, 2, dtype=np.int64)
MR_BASES_64BIT = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def _generate_small_primes(limit: int) -> tuple[int, ...]:
    """Return all odd primes up to limit using a simple sieve."""
    sieve = np.ones(limit + 1, dtype=bool)
    sieve[:3] = False
    for p in range(3, int(limit**0.5) + 1, 2):
        if sieve[p]:
            sieve[p * p :: 2 * p] = False
    return tuple(int(p) for p in range(3, limit + 1, 2) if sieve[p])


SIEVE_PRIMES = _generate_small_primes(199)


def is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin primality test for all 64-bit integers."""
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    for p in SIEVE_PRIMES:
        if n == p:
            return True
        if n % p == 0:
            return False

    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1

    for a in MR_BASES_64BIT:
        if a >= n:
            break
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def build_candidate_dataset(
    primes: np.ndarray,
    actual_gaps: np.ndarray | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray | None]:
    """Build vectorized (p, k) candidate features for all surviving offsets."""
    primes = np.asarray(primes, dtype=np.int64)
    candidates = primes[:, None] + CANDIDATE_OFFSETS[None, :]

    alive = np.ones(candidates.shape, dtype=bool)
    for q in SIEVE_PRIMES:
        alive &= (candidates == q) | (candidates % q != 0)

    rank_grid = np.cumsum(alive, axis=1)
    row_idx, off_idx = np.where(alive)
    kept_k = CANDIDATE_OFFSETS[off_idx]
    kept_primes = primes[row_idx]
    kept_cands = kept_primes + kept_k

    # Spacing from previous surviving candidate for the same base prime.
    same_row = np.r_[False, row_idx[1:] == row_idx[:-1]]
    prev_k = np.where(same_row, np.r_[0, kept_k[:-1]], 0)
    gap_from_prev = kept_k - prev_k

    log_p = np.log(kept_primes)
    survivor_rank = rank_grid[row_idx, off_idx]
    total_survivors = rank_grid[:, -1][row_idx]

    X_cand = pd.DataFrame({
        "k": kept_k.astype(np.float64),
        "log_prime": log_p,
        "k_over_log_prime": kept_k / log_p,
        "survivor_rank": survivor_rank.astype(np.float64),
        "gap_from_prev_survivor": gap_from_prev.astype(np.float64),
        "total_survivors_120": total_survivors.astype(np.float64),
        "p_mod_6": (kept_primes % 6).astype(np.float64),
        "p_mod_30": (kept_primes % 30).astype(np.float64),
        "p_mod_210": (kept_primes % 210).astype(np.float64),
        "cand_mod_6": (kept_cands % 6).astype(np.float64),
        "cand_mod_30": (kept_cands % 30).astype(np.float64),
    })

    y_cand: np.ndarray | None = None
    if actual_gaps is not None:
        actual_gaps = np.asarray(actual_gaps, dtype=np.int64)
        y_cand = (kept_k == actual_gaps[row_idx]).astype(np.int8)

    return X_cand, row_idx, kept_k, y_cand


def rank_candidates_by_prime(
    row_idx: np.ndarray,
    kept_k: np.ndarray,
    scores: np.ndarray,
    n_primes: int,
) -> list[list[int]]:
    """Group scored (p, k) candidates by prime index and sort descending by probability."""
    grouped: list[list[int]] = [[] for _ in range(n_primes)]
    # Sort globally by (row_idx asc, score desc) to avoid per-row sorting overhead.
    order = np.lexsort((-scores, row_idx))
    sorted_rows = row_idx[order]
    sorted_k = kept_k[order]

    split_points = np.flatnonzero(np.diff(sorted_rows)) + 1
    starts = np.r_[0, split_points]
    ends = np.r_[split_points, len(sorted_rows)]
    for s, e in zip(starts, ends):
        r = int(sorted_rows[s])
        grouped[r] = sorted_k[s:e].tolist()
    return grouped


def find_next_prime_hybrid(
    base_odd: int,
    ranked_offsets: list[int],
) -> tuple[int, int]:
    """Verify ML-ranked surviving candidates first, then ensure the smallest prime > base_odd."""
    best_found_gap: int | None = None
    checked: set[int] = set()
    for gap in ranked_offsets[:5]:
        checked.add(gap)
        if is_prime(base_odd + gap):
            best_found_gap = gap
            break

    # Check surviving offsets strictly smaller than best_found_gap in ascending order.
    for gap in sorted(ranked_offsets):
        if best_found_gap is not None and gap >= best_found_gap:
            break
        if gap not in checked and is_prime(base_odd + gap):
            return gap, base_odd + gap

    if best_found_gap is not None:
        return best_found_gap, base_odd + best_found_gap

    gap = MAX_CANDIDATE_OFFSET + 2
    while True:
        if is_prime(base_odd + gap):
            return gap, base_odd + gap
        gap += 2


def predict_single(bundle: dict, input_x: int) -> dict[str, int | bool]:
    """Predict next prime for any integer X using the saved Hybrid pipeline."""
    if input_x < 2:
        return {
            "X": input_x,
            "is_input_prime": False,
            "ml_top_gap": 2 - input_x,
            "hybrid_gap": 2 - input_x,
            "next_prime": 2,
        }
    if input_x == 2:
        return {
            "X": 2,
            "is_input_prime": True,
            "ml_top_gap": 1,
            "hybrid_gap": 1,
            "next_prime": 3,
        }

    input_is_prime = is_prime(input_x)
    # Normalize even integers to base_odd = X - 1 so odd candidates >= X + 1 are scored.
    base_odd = input_x - 1 if input_x % 2 == 0 else input_x
    shift = input_x - base_odd

    X_cand, row_idx, kept_k, _ = build_candidate_dataset(np.array([base_odd], dtype=np.int64))
    probs = bundle["classifier"].predict_proba(X_cand)[:, 1]
    ranked = rank_candidates_by_prime(row_idx, kept_k, probs, 1)[0]

    ml_top_gap = (ranked[0] - shift) if ranked else (2 - shift)
    _, next_prime = find_next_prime_hybrid(base_odd, ranked)
    return {
        "X": input_x,
        "is_input_prime": input_is_prime,
        "ml_top_gap": ml_top_gap,
        "hybrid_gap": next_prime - input_x,
        "next_prime": next_prime,
    }


def extract_linear_equation(
    surrogate: Pipeline,
    feature_names: list[str],
) -> tuple[float, dict[str, float]]:
    """Convert standardized logistic regression weights into raw-feature linear coefficients."""
    scaler: StandardScaler = surrogate.named_steps["scaler"]
    logreg: LogisticRegression = surrogate.named_steps["logreg"]

    w_std = logreg.coef_[0]
    b_std = float(logreg.intercept_[0])
    means = scaler.mean_
    scales = scaler.scale_

    w_raw = w_std / scales
    b_raw = b_std - float(np.sum((w_std * means) / scales))
    weights = {name: float(coef) for name, coef in zip(feature_names, w_raw)}
    return b_raw, weights


def train_and_save() -> dict:
    """Train candidate scorer + interpretable surrogates, evaluate, and save model bundle."""
    df = pd.read_excel(DATA_PATH)
    df = df.dropna(subset=["Difference"]).copy()
    df = df[df["Prime Number"] > 2].reset_index(drop=True)

    primes = df["Prime Number"].astype(np.int64).to_numpy()
    actual_gaps = df["Difference"].astype(np.int64).to_numpy()

    primes_train, primes_test, gaps_train, gaps_test = train_test_split(
        primes, actual_gaps, test_size=0.2, shuffle=False
    )

    X_cand_train, _, _, y_cand_train = build_candidate_dataset(primes_train, gaps_train)
    X_cand_test, row_test, k_test, y_cand_test = build_candidate_dataset(primes_test, gaps_test)
    feature_names = list(X_cand_train.columns)

    classifier = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.08,
        max_depth=6,
        min_samples_leaf=40,
        random_state=42,
    )
    classifier.fit(X_cand_train, y_cand_train)

    # Fit interpretable surrogates so the user can inspect explicit equations & tree rules.
    surrogate_linear = Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(max_iter=500, random_state=42)),
    ])
    surrogate_linear.fit(X_cand_train, y_cand_train)

    surrogate_tree = DecisionTreeClassifier(max_depth=3, random_state=42)
    surrogate_tree.fit(X_cand_train, y_cand_train)
    tree_rules = export_text(surrogate_tree, feature_names=feature_names)

    # Compute permutation importance on a fast subset of unseen test candidates.
    sample_n = min(50000, len(X_cand_test))
    perm = permutation_importance(
        classifier,
        X_cand_test.iloc[:sample_n],
        y_cand_test[:sample_n],
        n_repeats=3,
        random_state=42,
        n_jobs=-1,
    )
    importances = {
        name: float(val)
        for name, val in sorted(
            zip(feature_names, perm.importances_mean),
            key=lambda item: item[1],
            reverse=True,
        )
    }

    probs_test = classifier.predict_proba(X_cand_test)[:, 1]
    ranked_per_prime = rank_candidates_by_prime(row_test, k_test, probs_test, len(primes_test))

    ml_top1_gaps = np.empty(len(primes_test), dtype=np.int64)
    hybrid_gaps = np.empty(len(primes_test), dtype=np.int64)
    top3_hits = 0
    top5_hits = 0

    for idx, ranked in enumerate(ranked_per_prime):
        ml_top1_gaps[idx] = ranked[0] if ranked else 2
        actual_gap = int(gaps_test[idx])
        if actual_gap in ranked[:3]:
            top3_hits += 1
        if actual_gap in ranked[:5]:
            top5_hits += 1
        hybrid_gap, _ = find_next_prime_hybrid(int(primes_test[idx]), ranked)
        hybrid_gaps[idx] = hybrid_gap

    n_test = len(primes_test)
    ml_exact_pct = float(np.mean(ml_top1_gaps == gaps_test) * 100.0)
    ml_top3_pct = float(top3_hits / n_test * 100.0)
    ml_top5_pct = float(top5_hits / n_test * 100.0)
    ml_mae = float(mean_absolute_error(gaps_test, ml_top1_gaps))
    ml_rmse = float(np.sqrt(mean_squared_error(gaps_test, ml_top1_gaps)))

    hybrid_exact_pct = float(np.mean(hybrid_gaps == gaps_test) * 100.0)
    hybrid_mae = float(mean_absolute_error(gaps_test, hybrid_gaps))
    hybrid_rmse = float(np.sqrt(mean_squared_error(gaps_test, hybrid_gaps)))

    summary = pd.DataFrame([
        {
            "Pipeline": "Pure ML (Candidate Scorer p, k)",
            "MAE": round(ml_mae, 4),
            "RMSE": round(ml_rmse, 4),
            "Exact_Match_%": round(ml_exact_pct, 2),
            "Top3_Hit_%": round(ml_top3_pct, 2),
            "Top5_Hit_%": round(ml_top5_pct, 2),
        },
        {
            "Pipeline": "Hybrid (ML Ranked + Miller-Rabin)",
            "MAE": round(hybrid_mae, 4),
            "RMSE": round(hybrid_rmse, 4),
            "Exact_Match_%": round(hybrid_exact_pct, 2),
            "Top3_Hit_%": "-",
            "Top5_Hit_%": "-",
        },
    ])

    print("\nPipeline Comparison (Unseen Larger Primes Test Set):")
    print(summary.to_string(index=False))

    results = pd.DataFrame({
        "Prime Number": primes_test,
        "Actual Difference": gaps_test,
        "ML Top-1 Gap": ml_top1_gaps,
        "Hybrid Gap": hybrid_gaps,
        "Predicted Next Prime": primes_test + hybrid_gaps,
        "Actual Next Prime": primes_test + gaps_test,
        "Exact Match": (primes_test + hybrid_gaps) == (primes_test + gaps_test),
    })

    print("\nPrediction Comparison (First 20 Test Primes):")
    print(results.head(20).to_string(index=False))

    bundle = {
        "classifier": classifier,
        "surrogate_linear": surrogate_linear,
        "tree_rules": tree_rules,
        "feature_names": feature_names,
        "importances": importances,
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"\nSaved trained model bundle to: {MODEL_PATH}")

    print("\nSingle Input Examples:")
    for test_x in (31, 32, 1020389, 1299709):
        out = predict_single(bundle, test_x)
        print(
            f"  X = {out['X']} (prime={out['is_input_prime']}) | "
            f"ML Top-1 y_hat = {out['ml_top_gap']} | "
            f"Hybrid Verified y_hat = {out['hybrid_gap']} -> Next Prime = {out['next_prime']}"
        )

    return bundle


def load_or_train() -> dict:
    """Load saved model bundle if present, otherwise train and save it."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    print("No saved model found. Training once and saving to model.joblib...")
    return train_and_save()


def show_equation(bundle: dict) -> None:
    """Display the pipeline equations, surrogate formula, feature weights, and tree rules."""
    feature_names: list[str] = bundle["feature_names"]
    intercept, raw_weights = extract_linear_equation(bundle["surrogate_linear"], feature_names)

    print("\n=== 1. Master Pipeline Equation ===")
    print("  Step A (Score each surviving gap k):  P(k | X) = sigmoid(Model(X, k))")
    print("  Step B (ML top prediction):           y_hat_ML = argmax_{k in Survivors(X)} P(k | X)")
    print("  Step C (Hybrid verified output):      Next Prime = X + y_hat_verified")

    print("\n=== 2. Learned Surrogate Equation (Logistic Approximation in Raw Units) ===")
    terms = [f"{intercept:+.6f}"]
    for name in feature_names:
        coef = raw_weights[name]
        terms.append(f"({coef:+.6f} * {name})")
    print("  logit(P) = " + " ".join(terms[:4]))
    for i in range(4, len(terms), 3):
        print("             " + " ".join(terms[i : i + 3]))
    print("  P(next prime = X + k) = 1 / (1 + exp(-logit(P)))")

    print("\n=== 3. Main Model (HistGradientBoosting) Permutation Importance ===")
    for name, score in bundle["importances"].items():
        print(f"  {name:<24s}: {score:+.6f}")

    print("\n=== 4. Top Decision Rules (Depth-3 Tree Approximation) ===")
    print(bundle["tree_rules"])


def run_interactive(bundle: dict) -> None:
    """Prompt the user repeatedly for any integer X and display the predicted next prime."""
    print("Interactive Mode (type an integer X, or 'q' to quit):")
    while True:
        raw = input("Enter X: ").strip()
        if raw.lower() in {"q", "quit", "exit"}:
            break
        try:
            x_val = int(raw)
        except ValueError:
            print("Please enter a valid integer (e.g. 31 or 1020389).")
            continue
        out = predict_single(bundle, x_val)
        print(
            f"  X = {out['X']} (prime={out['is_input_prime']}) | "
            f"ML Top-1 y_hat = {out['ml_top_gap']} | "
            f"Hybrid Verified y_hat = {out['hybrid_gap']} -> Next Prime = {out['next_prime']}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hybrid ML + Miller-Rabin Next Prime Predictor"
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("train", help="Train model, evaluate on test primes, and save model.joblib")

    predict_parser = subparsers.add_parser("predict", help="Predict next prime for a given integer X")
    predict_parser.add_argument("x", type=int, help="Input integer X")

    subparsers.add_parser("equation", help="Show the model equation, feature weights, and tree rules")
    subparsers.add_parser("interactive", help="Enter numbers interactively to predict next primes")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.command == "train":
        train_and_save()
    elif args.command == "predict":
        bundle = load_or_train()
        out = predict_single(bundle, args.x)
        print(
            f"X = {out['X']} (prime={out['is_input_prime']}) | "
            f"ML Top-1 y_hat = {out['ml_top_gap']} | "
            f"Hybrid Verified y_hat = {out['hybrid_gap']} -> Next Prime = {out['next_prime']}"
        )
    elif args.command == "equation":
        bundle = load_or_train()
        show_equation(bundle)
    elif args.command == "interactive":
        bundle = load_or_train()
        run_interactive(bundle)
    else:
        train_and_save()
        print("\nCommands you can run now:")
        print("  uv run main.py predict 1020389")
        print("  uv run main.py equation")
        print("  uv run main.py interactive")


if __name__ == "__main__":
    main()
