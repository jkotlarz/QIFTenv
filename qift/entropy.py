"""
qift.entropy – Entropia von Neumanna / entropia splątania między grupami cech
=============================================================================
Moduł implementuje dwa pokrewne tryby analizy dla dowolnego podziału qubitów
(cech) na subsystemy A i B:

1. entanglement_state  [DOMYŚLNY]
   Entropia splątania dla pojedynczego stanu |ψ⟩:
     ρ = |ψ⟩⟨ψ|
     ρ_A = Tr_B(ρ)
     S(ρ_A) = −Tr(ρ_A log ρ_A)
   Ten tryb odpowiada wcześniejszej idei stosowanej w starszym kodzie:
   dla każdego rekordu liczymy entropię splątania między wybranymi grupami cech,
   a następnie agregujemy wyniki w obrębie grup (np. województwo × rok).

2. mixed_group
   Entropia subsystemu liczona z empirycznej macierzy gęstości grupy rekordów:
     ρ_J = (1/M) Σ_m |ψ_m⟩⟨ψ_m|
     ρ_A = Tr_B(ρ_J)
     S(ρ_A) = −Tr(ρ_A log ρ_A)
   To odpowiada podejściu ensemble / makro dla grup obserwacji.

Zawiera
-------
  split_features_to_qubit_groups()   – przypisanie cech (qubitów) do grup A i B
  density_matrix_from_state()         – ρ = |ψ⟩⟨ψ| dla pojedynczego stanu
  density_matrix_from_states()        – ρ = (1/M) Σ |ψ⟩⟨ψ| dla grupy stanów
  partial_trace()                     – ślad częściowy po dowolnym subsystemie
  von_neumann_entropy()               – S(ρ) = −Tr(ρ log ρ)
  state_entanglement_entropy()        – entropia splątania pojedynczego stanu
  compute_entropy_per_group()         – agregacja entropii per grupa i czas
  make_entropy_subplot_4x4()          – wykres 4×4 per województwo
  run_entropy_analysis()              – oblicz + zapisz CSV + narysuj
"""

from __future__ import annotations

import math
import os
from typing import Literal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Podział cech na grupy qubitów
# ---------------------------------------------------------------------------

def split_features_to_qubit_groups(
    features: list[str],
    group_a: list[str] | list[int] | None = None,
    group_b: list[str] | list[int] | None = None,
    n_group_a: int | None = None,
) -> tuple[list[int], list[int], list[str], list[str]]:
    """
    Przypisuje cechy (kubity) do dwóch subsystemów: A i B.

    Jeśli podano tylko group_a, to B jest dopełnieniem. Jeśli podano tylko
    group_b, to A jest dopełnieniem. Jeśli nie podano nic – A to pierwsza
    połowa cech, B to reszta.
    """
    n = len(features)
    if n < 2:
        raise ValueError("Do analizy entropii potrzebne są co najmniej 2 cechy/qubity.")

    feat_to_idx = {f: i for i, f in enumerate(features)}

    def resolve_group(group: list[str] | list[int] | None) -> list[int] | None:
        if group is None:
            return None
        out: list[int] = []
        for x in group:
            if isinstance(x, str):
                if x not in feat_to_idx:
                    raise ValueError(f"Cecha '{x}' nie istnieje w features: {features}")
                out.append(feat_to_idx[x])
            else:
                out.append(int(x))
        return out

    idx_a = resolve_group(group_a)
    idx_b = resolve_group(group_b)

    if idx_a is None and idx_b is None:
        if n_group_a is not None:
            if not (1 <= n_group_a < n):
                raise ValueError(f"n_group_a={n_group_a} musi być z przedziału [1, {n-1}].")
            idx_a = list(range(n_group_a))
            idx_b = [i for i in range(n) if i not in set(idx_a)]
        else:
            idx_a = list(range(n // 2))
            idx_b = [i for i in range(n) if i not in set(idx_a)]
    elif idx_a is None:
        idx_a = [i for i in range(n) if i not in set(idx_b)]
    elif idx_b is None:
        idx_b = [i for i in range(n) if i not in set(idx_a)]

    idx_a = sorted(dict.fromkeys(idx_a))
    idx_b = sorted(dict.fromkeys(idx_b))

    overlap = set(idx_a) & set(idx_b)
    if overlap:
        raise ValueError(
            f"Grupy A i B nakładają się na indeksach: {sorted(overlap)}. "
            "Każda cecha może należeć tylko do jednej grupy."
        )
    if len(idx_a) == 0:
        raise ValueError("Subsystem A jest pusty – podaj co najmniej jedną cechę.")
    if len(idx_b) == 0:
        raise ValueError("Subsystem B jest pusty – podaj co najmniej jedną cechę.")
    if set(idx_a) | set(idx_b) != set(range(n)):
        missing = sorted(set(range(n)) - (set(idx_a) | set(idx_b)))
        raise ValueError(
            f"Podział A/B nie pokrywa wszystkich qubitów. Brakujące indeksy: {missing}."
        )

    features_a = [features[i] for i in idx_a]
    features_b = [features[i] for i in idx_b]
    return idx_a, idx_b, features_a, features_b


# ---------------------------------------------------------------------------
# 2. Macierze gęstości
# ---------------------------------------------------------------------------

def _normalize_density_matrix(rho: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    rho = np.asarray(rho, dtype=np.complex128)
    rho = (rho + rho.conj().T) / 2.0
    trace = np.real(np.trace(rho))
    if abs(trace) <= eps:
        raise ValueError("Macierz gęstości ma zerowy ślad – nie można znormalizować.")
    rho = rho / trace
    return rho


def density_matrix_from_state(state: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    """Buduje macierz gęstości czystego stanu: ρ = |ψ⟩⟨ψ|."""
    psi = np.asarray(state, dtype=np.complex128).reshape(-1)
    norm = np.linalg.norm(psi)
    if norm <= eps:
        raise ValueError("Wektor stanu ma zerową normę.")
    psi = psi / norm
    rho = np.outer(psi, psi.conj())
    return _normalize_density_matrix(rho, eps=eps)


def density_matrix_from_states(
    Psi_subset: np.ndarray,
    regularize: bool = False,
    eps: float = 1e-15,
) -> np.ndarray:
    """
    Wyznacza empiryczną macierz gęstości ρ z zestawu wektorów stanu.

    Domyślnie nie stosuje sztucznej regularyzacji widma, aby zachować zgodność
    z wcześniejszą ideą entropii splątania liczonej z czystych stanów. Opcję
    regularize pozostawiono dla trybu mixed_group.
    """
    Psi_c = np.asarray(Psi_subset, dtype=np.complex128)
    if Psi_c.ndim != 2:
        raise ValueError("Psi_subset musi mieć kształt (M, dim).")

    M = Psi_c.shape[0]
    if M == 0:
        raise ValueError("Pusty zbiór stanów – nie można zbudować macierzy gęstości.")

    rho = (Psi_c.conj().T @ Psi_c) / float(M)
    rho = (rho + rho.conj().T) / 2.0

    if regularize:
        eigvals, eigvecs = np.linalg.eigh(rho)
        eigvals = np.clip(np.real(eigvals), 0.0, None)
        if eigvals.sum() <= eps:
            raise ValueError("Widmo macierzy gęstości zanika po regularyzacji.")
        rho = eigvecs @ np.diag(eigvals) @ eigvecs.conj().T

    return _normalize_density_matrix(rho, eps=eps)


# ---------------------------------------------------------------------------
# 3. Ślad częściowy
# ---------------------------------------------------------------------------

def partial_trace(
    rho: np.ndarray,
    n_qubits: int,
    keep_qubits: list[int],
) -> np.ndarray:
    """
    Oblicza ślad częściowy macierzy gęstości ρ po qubitach spoza keep_qubits.

    Obsługuje dowolny podzbiór qubitów zachowywanych w subsystemie A.
    """
    dim = 2 ** n_qubits
    if rho.shape != (dim, dim):
        raise ValueError(
            f"Oczekiwano macierzy ({dim}, {dim}), otrzymano {rho.shape}. "
            f"Sprawdź n_qubits={n_qubits}."
        )

    keep_qubits = sorted(dict.fromkeys(int(q) for q in keep_qubits))
    if any(q < 0 or q >= n_qubits for q in keep_qubits):
        raise ValueError(f"Niepoprawne keep_qubits={keep_qubits} dla n_qubits={n_qubits}.")

    trace_qubits = sorted([q for q in range(n_qubits) if q not in set(keep_qubits)])
    rho_tensor = rho.reshape([2] * (2 * n_qubits))

    for q in reversed(trace_qubits):
        current_n = rho_tensor.ndim // 2
        rho_tensor = np.trace(rho_tensor, axis1=q, axis2=q + current_n)

    dim_a = 2 ** len(keep_qubits)
    rho_a = rho_tensor.reshape(dim_a, dim_a)
    rho_a = (rho_a + rho_a.conj().T) / 2.0
    return _normalize_density_matrix(rho_a)


# ---------------------------------------------------------------------------
# 4. Entropia von Neumanna
# ---------------------------------------------------------------------------

def von_neumann_entropy(
    rho: np.ndarray,
    base: str = "nats",
    eps: float = 1e-15,
) -> float:
    """Oblicza entropię von Neumanna S(ρ) = −Tr(ρ log ρ)."""
    eigvals = np.linalg.eigvalsh(np.asarray(rho, dtype=np.complex128))
    eigvals = np.real(eigvals)
    eigvals = eigvals[eigvals > eps]

    if eigvals.size == 0:
        return 0.0

    eigvals = eigvals / eigvals.sum()

    if base == "bits":
        log_fn = np.log2
    elif base == "dits":
        log_fn = np.log10
    else:
        log_fn = np.log

    return float(-np.sum(eigvals * log_fn(eigvals)))


def von_neumann_entropy_subsystem(
    rho: np.ndarray,
    n_qubits: int,
    keep_qubits: list[int],
    base: str = "nats",
    eps: float = 1e-15,
) -> float:
    """Oblicza entropię von Neumanna subsystemu A = S(ρ_A)."""
    rho_a = partial_trace(rho, n_qubits, keep_qubits)
    return von_neumann_entropy(rho_a, base=base, eps=eps)


def state_entanglement_entropy(
    state: np.ndarray,
    n_qubits: int,
    keep_qubits: list[int],
    base: str = "nats",
    eps: float = 1e-15,
) -> float:
    """Entropia splątania pojedynczego stanu |ψ⟩ dla dowolnego podziału A|B."""
    rho = density_matrix_from_state(state, eps=eps)
    return von_neumann_entropy_subsystem(rho, n_qubits, keep_qubits, base=base, eps=eps)


# ---------------------------------------------------------------------------
# 5. Główna funkcja: entropia per grupa i czas
# ---------------------------------------------------------------------------

def compute_entropy_per_group(
    data: pd.DataFrame,
    Psi: np.ndarray,
    features: list[str],
    group_a: list[str] | list[int] | None = None,
    group_b: list[str] | list[int] | None = None,
    n_group_a: int | None = None,
    base: str = "nats",
    group_col: str = "voivodeship_name",
    year_col: str = "year",
    mode: Literal["entanglement_state", "mixed_group"] = "entanglement_state",
    aggregate: Literal["mean", "median", "sum", "min", "max"] = "mean",
    regularize: bool = False,
    eps: float = 1e-15,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Oblicza entropię dla każdej kombinacji (grupa × rok).

    Tryby:
    - entanglement_state: licz entropię splątania dla każdego rekordu osobno,
      a potem agreguj ją w obrębie grupy; to odpowiada wcześniejszej idei.
    - mixed_group: zbuduj jedną macierz gęstości z całej grupy i policz entropię
      subsystemu z tej macierzy.
    """
    if verbose:
        print("=" * 80)
        print("ENTROPIA VON NEUMANNA / SPLĄTANIA MIĘDZY GRUPAMI CECH")
        print("=" * 80)

    if Psi.ndim != 2:
        raise ValueError("Psi musi mieć kształt (N, 2^n_qubits).")
    if len(data) != Psi.shape[0]:
        raise ValueError(
            f"Niespójność liczby rekordów: len(data)={len(data)}, Psi.shape[0]={Psi.shape[0]}."
        )

    n_qubits = int(round(math.log2(Psi.shape[1])))
    if 2 ** n_qubits != Psi.shape[1]:
        raise ValueError(
            f"Wymiar przestrzeni Hilberta ({Psi.shape[1]}) nie jest potęgą 2."
        )
    if n_qubits != len(features):
        raise ValueError(
            f"Liczba qubitów ({n_qubits}) nie zgadza się z liczbą cech ({len(features)})."
        )

    idx_a, idx_b, features_a, features_b = split_features_to_qubit_groups(
        features=features,
        group_a=group_a,
        group_b=group_b,
        n_group_a=n_group_a,
    )

    if verbose:
        print(f"  Tryb analizy          : {mode}")
        print(f"  Agregacja             : {aggregate}")
        print(f"  Liczba qubitów        : {n_qubits}")
        print(f"  Subsystem A           : {features_a}  [kubity: {idx_a}]")
        print(f"  Subsystem B           : {features_b}  [kubity: {idx_b}]")
        print(f"  Jednostka entropii    : {base}")
        print()

    agg_map = {
        "mean": np.mean,
        "median": np.median,
        "sum": np.sum,
        "min": np.min,
        "max": np.max,
    }
    agg_fn = agg_map[aggregate]

    rows = []
    groups = data[group_col].dropna().unique() if group_col in data.columns else ["all"]
    years = sorted(data[year_col].dropna().unique()) if year_col in data.columns else [None]

    for region in sorted(groups):
        for year in years:
            if year is not None and group_col in data.columns:
                mask = (data[group_col] == region) & (data[year_col] == year)
            elif group_col in data.columns:
                mask = data[group_col] == region
            else:
                mask = pd.Series(True, index=data.index)

            idx = data.index[mask].to_numpy()
            M = len(idx)
            if M == 0:
                continue

            Psi_sub = np.asarray(Psi[idx], dtype=np.complex128)

            if mode == "entanglement_state":
                S_A_values = [
                    state_entanglement_entropy(psi, n_qubits, idx_a, base=base, eps=eps)
                    for psi in Psi_sub
                ]
                S_B_values = [
                    state_entanglement_entropy(psi, n_qubits, idx_b, base=base, eps=eps)
                    for psi in Psi_sub
                ]
                S_total_values = [
                    von_neumann_entropy(density_matrix_from_state(psi, eps=eps), base=base, eps=eps)
                    for psi in Psi_sub
                ]

                S_A = float(agg_fn(S_A_values))
                S_B = float(agg_fn(S_B_values))
                S_total = float(agg_fn(S_total_values))
                S_A_std = float(np.std(S_A_values)) if M > 1 else 0.0
                S_B_std = float(np.std(S_B_values)) if M > 1 else 0.0
                S_total_std = float(np.std(S_total_values)) if M > 1 else 0.0
            else:
                rho_full = density_matrix_from_states(Psi_sub, regularize=regularize, eps=eps)
                S_A = von_neumann_entropy_subsystem(rho_full, n_qubits, idx_a, base=base, eps=eps)
                S_B = von_neumann_entropy_subsystem(rho_full, n_qubits, idx_b, base=base, eps=eps)
                S_total = von_neumann_entropy(rho_full, base=base, eps=eps)
                S_A_std = 0.0
                S_B_std = 0.0
                S_total_std = 0.0

            rows.append({
                group_col: region,
                year_col: year,
                "S_A": S_A,
                "S_B": S_B,
                "S_total": S_total,
                "S_A_std": S_A_std,
                "S_B_std": S_B_std,
                "S_total_std": S_total_std,
                "n_obs": M,
                "features_A": str(features_a),
                "features_B": str(features_b),
                "base": base,
                "mode": mode,
                "aggregate": aggregate,
                "n_qubits_A": len(idx_a),
                "n_qubits_B": len(idx_b),
            })

        if verbose:
            print(f"  ✓ {region}")

    result = pd.DataFrame(rows)
    if verbose:
        print(f"\n  Łącznie rekordów wynikowych: {len(result)}")
        print()
    return result


# ---------------------------------------------------------------------------
# 6. Wykres 4×4
# ---------------------------------------------------------------------------

def make_entropy_subplot_4x4(
    entropy_df: pd.DataFrame,
    output_dir: str = "output",
    filename: str | None = None,
    entropy_col: str = "S_A",
    group_col: str = "voivodeship_name",
    year_col: str = "year",
    title: str | None = None,
    y_label: str | None = None,
    color: str = "navy",
    anomaly_col: str | None = "anomaly_flag_joint",
    anomaly_color: str = "gold",
    anomaly_edge: str = "red",
    data_ref: pd.DataFrame | None = None,
    max_regions: int = 16,
    figsize: tuple = (18, 14),
    dpi: int = 300,
    tag: str = "",
) -> str:
    """Generuje wykres subplot 4×4 entropii per województwo i czas."""
    os.makedirs(output_dir, exist_ok=True)

    df = entropy_df.copy()
    if group_col not in df.columns:
        raise ValueError(f"Brak kolumny '{group_col}' w entropy_df.")
    if entropy_col not in df.columns:
        raise ValueError(
            f"Brak kolumny '{entropy_col}' w entropy_df. Dostępne: {list(df.columns)}"
        )

    regions = sorted(df[group_col].dropna().unique())
    n_reg = min(len(regions), max_regions)
    regions = regions[:n_reg]

    if title is None:
        col_labels = {"S_A": "S(ρ_A)", "S_B": "S(ρ_B)", "S_total": "S(ρ)"}
        lbl = col_labels.get(entropy_col, entropy_col)
        mode_lbl = str(df["mode"].iloc[0]) if "mode" in df.columns and len(df) > 0 else ""
        title = f"Ewolucja czasowa entropii {lbl} per województwo [{mode_lbl}]"
    if y_label is None:
        y_label = entropy_col

    if filename is None:
        suf = f"_{tag}" if tag else ""
        filename = f"plot_entropy_4x4_{entropy_col}{suf}.png"

    anomaly_map: dict[tuple, bool] = {}
    anom_src = None
    if anomaly_col is not None:
        if data_ref is not None and anomaly_col in data_ref.columns:
            anom_src = data_ref
        elif anomaly_col in df.columns:
            anom_src = df
        if anom_src is not None:
            for _, row in anom_src.iterrows():
                key = (row.get(group_col), row.get(year_col))
                anomaly_map[key] = bool(row[anomaly_col])

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(4, 4, figsize=figsize, sharex=True, sharey=True, squeeze=False)
    flat = axes.flatten()

    for ax in flat[n_reg:]:
        ax.set_visible(False)

    for ax, region in zip(flat[:n_reg], regions):
        sub = df[df[group_col] == region].sort_values(year_col)
        years_r = sub[year_col].to_numpy()
        entropy_r = sub[entropy_col].to_numpy(dtype=float)

        ax.plot(years_r, entropy_r, color=color, marker="o", linewidth=1.8, markersize=4, zorder=3)

        if anomaly_map:
            anom_years = [y for y in years_r if anomaly_map.get((region, y), False)]
            anom_vals = [
                float(sub.loc[sub[year_col] == y, entropy_col].iloc[0])
                for y in anom_years
                if len(sub.loc[sub[year_col] == y, entropy_col]) > 0
            ]
            if anom_years:
                ax.scatter(
                    anom_years,
                    anom_vals,
                    s=90,
                    color=anomaly_color,
                    edgecolors=anomaly_edge,
                    linewidths=1.5,
                    zorder=5,
                )

        ax.set_title(region, fontsize=9, fontweight="bold")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    fig.text(0.5, 0.01, "Rok", ha="center", fontsize=11)
    fig.text(0.01, 0.5, y_label, va="center", rotation="vertical", fontsize=11)
    plt.tight_layout(rect=[0.03, 0.03, 1.0, 0.97])

    path = os.path.join(output_dir, filename)
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Wykres zapisano: {path}")
    return path


# ---------------------------------------------------------------------------
# 7. All-in-one
# ---------------------------------------------------------------------------

def run_entropy_analysis(
    data: pd.DataFrame,
    Psi: np.ndarray,
    features: list[str],
    group_a: list[str] | list[int] | None = None,
    group_b: list[str] | list[int] | None = None,
    n_group_a: int | None = None,
    base: str = "nats",
    entropy_col: str = "S_A",
    output_dir: str = "output",
    tag: str = "",
    group_col: str = "voivodeship_name",
    year_col: str = "year",
    anomaly_col: str | None = "anomaly_flag_joint",
    mode: Literal["entanglement_state", "mixed_group"] = "entanglement_state",
    aggregate: Literal["mean", "median", "sum", "min", "max"] = "mean",
    regularize: bool = False,
    eps: float = 1e-15,
    verbose: bool = True,
    save_csv: bool = True,
) -> tuple[pd.DataFrame, str]:
    """All-in-one: oblicza entropię i generuje wykres 4×4."""
    os.makedirs(output_dir, exist_ok=True)

    entropy_df = compute_entropy_per_group(
        data=data,
        Psi=Psi,
        features=features,
        group_a=group_a,
        group_b=group_b,
        n_group_a=n_group_a,
        base=base,
        group_col=group_col,
        year_col=year_col,
        mode=mode,
        aggregate=aggregate,
        regularize=regularize,
        eps=eps,
        verbose=verbose,
    )

    if save_csv:
        suf = f"_{tag}" if tag else ""
        csv_path = os.path.join(output_dir, f"qift_entropy_von_neumann{suf}.csv")
        entropy_df.to_csv(csv_path, index=False, encoding="utf-8")
        if verbose:
            print(f"  ✓ CSV zapisano: {csv_path}")

    plot_path = make_entropy_subplot_4x4(
        entropy_df=entropy_df,
        output_dir=output_dir,
        entropy_col=entropy_col,
        group_col=group_col,
        year_col=year_col,
        anomaly_col=anomaly_col,
        data_ref=data,
        tag=tag,
    )

    return entropy_df, plot_path
