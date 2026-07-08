"""
qift.topology  –  Part II: Topologia ZZ
========================================
Zawiera:
  • make_topology_pairs()        – lista par (i, j) dla n kubitów
  • default_topology_angles()    – kąty startowe z config lub zerowe
  • clip_topology_angles()       – przycięcie do przedziału konfiguracji
  • load_topology_from_file()    – wczytanie topologii z pliku CSV
  • save_topology_to_file()      – zapis topologii do pliku CSV
  • get_or_optimize_topology()   – zarządca: wczytaj / zoptymalizuj / domyślne
  • plot_topology()              – rysunek grafu topologicznego (NetworkX)
"""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

from qift.encoding import encode_quantum_states


# ---------------------------------------------------------------------------
# Pary kubitów
# ---------------------------------------------------------------------------

def make_topology_pairs(n_qubits: int) -> list[tuple[int, int]]:
    """Zwraca wszystkie pary (i, j) dla i < j."""
    return [(i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)]


# ---------------------------------------------------------------------------
# Kąty domyślne i przycinanie
# ---------------------------------------------------------------------------

def default_topology_angles(config: dict, topology_pairs: list) -> np.ndarray:
    """
    Zwraca kąty startowe (w radianach).
    Priorytet: initial_topology_angles_deg → initial_topology_angles_rad → rzz_angle.
    """
    n_params = len(topology_pairs)

    for key, converter in [
        ('initial_topology_angles_deg', np.deg2rad),
        ('initial_topology_angles_rad', lambda x: np.asarray(x, dtype=float)),
    ]:
        if key in config:
            arr = converter(np.asarray(config[key], dtype=float))
            if len(arr) == n_params:
                return arr
            print(
                f"⚠ {key} ma długość {len(arr)}, potrzeba {n_params}. "
                "Używam zerowych kątów startowych."
            )

    return np.full(n_params, float(config.get('rzz_angle', 0.0)), dtype=float)


def clip_topology_angles(x: np.ndarray, config: dict) -> np.ndarray:
    """Przycina kąty do przedziału z konfiguracji (domyślnie 0°–90°)."""
    lo = np.deg2rad(config.get('topology_bounds_deg', (0.0, 90.0))[0])
    hi = np.deg2rad(config.get('topology_bounds_deg', (0.0, 90.0))[1])
    return np.clip(np.asarray(x, dtype=float), lo, hi)


# ---------------------------------------------------------------------------
# Zapis / wczytanie pliku CSV
# ---------------------------------------------------------------------------

def load_topology_from_file(
    filepath: str,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """
    Wczytuje topologię ZZ z pliku CSV.
    Wymagane kolumny: pair_i, pair_j, angle_rad.

    Returns
    -------
    topology_pairs, best_angles
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Nie znaleziono pliku topologii: {filepath}")

    df = pd.read_csv(filepath)
    required = {'pair_i', 'pair_j', 'angle_rad'}
    if not required.issubset(df.columns):
        raise ValueError(f"Plik topologii musi zawierać kolumny: {required}, a ma: {set(df.columns)}")

    topology_pairs = list(zip(df['pair_i'].astype(int), df['pair_j'].astype(int)))
    best_angles = df['angle_rad'].astype(float).to_numpy()
    print(f"✓ Wczytano topologię: {filepath}  ({len(topology_pairs)} par)")
    return topology_pairs, best_angles


def save_topology_to_file(
    topology_pairs: list[tuple[int, int]],
    angles: np.ndarray,
    filepath: str,
) -> None:
    """Zapisuje topologię (pary + kąty) do pliku CSV."""
    angles = np.asarray(angles, dtype=float)
    if len(angles) != len(topology_pairs):
        raise ValueError(
            f"Liczba kątów ({len(angles)}) ≠ liczba par ({len(topology_pairs)})."
        )
    out_dir = os.path.dirname(filepath)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    pd.DataFrame({
        'pair_i':    [i for i, j in topology_pairs],
        'pair_j':    [j for i, j in topology_pairs],
        'angle_rad': angles,
        'angle_deg': np.rad2deg(angles),
    }).to_csv(filepath, index=False)
    print(f"✓ Zapisano topologię: {filepath}")


# ---------------------------------------------------------------------------
# Funkcja celu i optymalizacja lokalna
# ---------------------------------------------------------------------------

def _topology_objective(
    params: np.ndarray,
    data: pd.DataFrame,
    z_features: list[str],
    config: dict,
    topology_pairs: list,
) -> float:
    """−mean(mass_gap) + L2 regularyzacja."""
    from qift.projection import regularize_density, compute_spectral_decomposition

    params = clip_topology_angles(params, config)
    Psi_tmp = encode_quantum_states(data, z_features, topology_pairs, params, verbose=False)

    gaps = []
    for cid in sorted(data['class_id'].unique()):
        idx = np.where(data['class_id'].values == cid)[0]
        Psi_c = Psi_tmp[idx]
        if len(Psi_c) < 2:
            continue
        rho_c = regularize_density((Psi_c.conj().T @ Psi_c) / float(len(Psi_c)))
        spec = compute_spectral_decomposition(rho_c)
        if np.isfinite(spec['mass_gap']):
            gaps.append(spec['mass_gap'])

    if not gaps:
        return 1e6
    reg = config.get('topology_reg_lambda', 0.0001) * np.sum(params ** 2)
    return float(-np.mean(gaps) + reg)


def _random_local_search(
    x0: np.ndarray,
    data: pd.DataFrame,
    z_features: list[str],
    config: dict,
    topology_pairs: list,
    verbose: bool = True,
) -> dict:
    """Losowe strojenie lokalne kątów topologicznych (hill climbing)."""
    rng = np.random.default_rng(config.get('topology_random_seed', 49))
    step_schedule = config.get('topology_step_schedule_deg', [12.0, 8.0, 5.0, 3.0, 2.0])
    trials_per_stage = int(config.get('topology_trials_per_stage', 30))
    batch_size = int(config.get('topology_batch_size', 6))
    patience = int(config.get('topology_patience', 10))

    x_best = clip_topology_angles(x0, config)
    f_best = _topology_objective(x_best, data, z_features, config, topology_pairs)
    history = [{"stage": 0, "step_deg": None, "trial": 0, "cost": float(f_best)}]
    eval_counter = 1
    t0 = time.time()

    if verbose:
        print(f"✓ START objective = {f_best:.6f}")

    for stage_id, step_deg in enumerate(step_schedule, start=1):
        step_rad = np.deg2rad(step_deg)
        no_improve_count = 0
        if verbose:
            print(f"\nETAP {stage_id}: krok ~ {step_deg:.1f}°")

        for trial in range(1, trials_per_stage + 1):
            improved = False
            for _ in range(batch_size):
                direction = rng.normal(size=len(x_best))
                norm = np.linalg.norm(direction)
                if norm < 1e-12:
                    continue
                direction /= norm
                x_try = clip_topology_angles(
                    x_best + rng.uniform(0.3, 1.0) * step_rad * direction, config
                )
                f_try = _topology_objective(x_try, data, z_features, config, topology_pairs)
                eval_counter += 1

                if f_try < f_best - 1e-12:
                    x_best, f_best, improved = x_try, float(f_try), True
                    history.append({
                        "stage": stage_id, "step_deg": float(step_deg),
                        "trial": int(trial), "cost": f_best
                    })
                    if verbose:
                        print(f"  ✓ POPRAWA eval={eval_counter:04d} objective={f_best:.6f}")

            no_improve_count = 0 if improved else no_improve_count + 1
            if no_improve_count >= patience:
                if verbose:
                    print(f"  • early stop etapu {stage_id}")
                break

    return {
        "x": x_best.copy(), "fun": f_best,
        "history": history, "nfev": eval_counter,
        "success": True, "message": "Random local search finished",
    }


# ---------------------------------------------------------------------------
# Główny zarządca topologii
# ---------------------------------------------------------------------------

def get_or_optimize_topology(
    data: pd.DataFrame,
    z_features: list[str],
    config: dict,
) -> tuple[list, np.ndarray, dict | None]:
    """
    Zarządza topologią ZZ:
      – use_saved_topology=True i plik istnieje → wczytuje kąty jako start
      – optimize_topology=True                 → uruchamia optymalizację od best_angles
      – pozostałe                              → zwraca kąty domyślne

    Returns
    -------
    topology_pairs, best_angles, result (lub None)
    """
    print("=" * 80)
    print("CZĘŚĆ II: TOPOLOGIA ZZ")
    print("=" * 80)

    n_qubits = len(z_features)
    topology_pairs = make_topology_pairs(n_qubits)

    filepath = config.get('topology_file', 'output/best_topology_angles.csv')
    best_angles = None

    # 1. Spróbuj wczytać istniejącą topologię jako punkt startowy
    if config.get('use_saved_topology', False):
        try:
            pairs_loaded, angles_loaded = load_topology_from_file(filepath)
            if len(pairs_loaded) == len(topology_pairs):
                topology_pairs = pairs_loaded
                best_angles = clip_topology_angles(angles_loaded, config)
                print("✓ Używam zapisanej topologii jako punktu startowego optymalizacji.")
            else:
                print("⚠ Zapisana topologia nie pasuje do bieżącej liczby cech. Używam domyślnych kątów.")
        except FileNotFoundError:
            print("⚠ Nie znaleziono pliku topologii – używam domyślnych kątów.")

    # 2. Jeśli nic nie wczytano, ustaw start domyślny
    if best_angles is None:
        best_angles = default_topology_angles(config, topology_pairs)

    # 3. Opcjonalna optymalizacja
    if config.get('optimize_topology', False):
        print(f"✓ Kubitów = {n_qubits}, par = {len(topology_pairs)}")
        result = _random_local_search(best_angles, data, z_features, config, topology_pairs)
        best_angles = clip_topology_angles(result["x"], config)

        # archiwizacja starego pliku
        if os.path.exists(filepath):
            root, ext = os.path.splitext(filepath)
            backup_path = f"{root}_old{ext}"
            k = 1
            while os.path.exists(backup_path):
                backup_path = f"{root}_old{k}{ext}"
                k += 1
            os.replace(filepath, backup_path)
            print(f"✓ Zarchiwizowano poprzednią topologię: {backup_path}")

        save_topology_to_file(topology_pairs, best_angles, filepath)
        return topology_pairs, best_angles, result

    return topology_pairs, best_angles, None


# ---------------------------------------------------------------------------
# Wizualizacja grafu topologii
# ---------------------------------------------------------------------------

def plot_topology(
    features: list[str],
    topology_pairs: list[tuple[int, int]],
    topology_angles: np.ndarray,
    title: str = "Topologia ZZ",
    save_path: str | None = None,
) -> None:
    """
    Rysuje graf topologii ZZ.
    Grubość krawędzi ~ kąt; kolor: zielony (<10°), szary, czerwony (>45°).

    Parameters
    ----------
    features : list[str]
        Nazwy cech (węzłów).
    topology_pairs : list of (i, j)
    topology_angles : np.ndarray (radiany)
    title : str
    save_path : str | None
        Jeśli podane, zapisuje PNG; w przeciwnym razie plt.show().
    """
    G = nx.Graph()
    n = len(features)
    angles_pos = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = {features[i]: np.array([np.cos(angles_pos[i]), np.sin(angles_pos[i])]) for i in range(n)}
    for feat in features:
        G.add_node(feat)

    edge_colors, edge_widths, edge_labels = [], [], {}
    angles_deg = np.rad2deg(np.asarray(topology_angles, dtype=float))

    for (i, j), ang_deg in zip(topology_pairs, angles_deg):
        src, tgt = features[int(i)], features[int(j)]
        G.add_edge(src, tgt)
        edge_labels[(src, tgt)] = f"{ang_deg:.1f}°"
        edge_colors.append("green" if ang_deg < 10.0 else "red" if ang_deg > 45.0 else "gray")
        edge_widths.append(0.8 + 7.0 * (ang_deg / 90.0))

    fig, ax = plt.subplots(figsize=(9, 9))
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=2400, node_color="lightyellow",
                           edgecolors="black", linewidths=1.3)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=edge_colors,
                           width=edge_widths, alpha=0.9)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=7, font_weight="bold")
    nx.draw_networkx_edge_labels(G, pos, ax=ax, edge_labels=edge_labels, font_size=6,
                                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.7))
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_axis_off()
    ax.set_aspect("equal")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"✓ Zapisano wykres topologii: {save_path}")
        plt.close()
    else:
        plt.show()
