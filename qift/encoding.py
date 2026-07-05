"""
qift.encoding  –  Part I: Kodowanie danych do przestrzeni kubitów
==================================================================
Zawiera:
  • build_circuit()        – buduje obwód Ry–RZZ–Ry dla jednego rekordu
  • encode_quantum_states() – koduje wszystkie rekordy jako wektory stanów |ψ⟩
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from tqdm import tqdm

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Statevector


# ---------------------------------------------------------------------------
# Pomocnicze
# ---------------------------------------------------------------------------

def get_n_qubits(z_features: list[str]) -> int:
    """Zwraca liczbę kubitów = liczbę cech po skalowaniu."""
    n = len(z_features)
    if n < 1:
        raise ValueError("Lista z_features jest pusta.")
    return n


# ---------------------------------------------------------------------------
# Budowa obwodu kwantowego
# ---------------------------------------------------------------------------

def build_circuit(
    x_vec: np.ndarray,
    topology_pairs: list[tuple[int, int]],
    topology_angles: np.ndarray,
) -> QuantumCircuit:
    """
    Buduje obwód kwantowy Ry – RZZ – Ry dla jednego rekordu.

    Schemat:
      • warstwa Ry: angle_i = clip(x_vec[i], 0, 1) * π/2
      • warstwa RZZ: dla każdej pary (i, j) z topologii
      • warstwa Ry: ponowne obroty

    Parameters
    ----------
    x_vec : np.ndarray
        Wektor cech znormalizowanych do [0, 1], długość = n_qubits.
    topology_pairs : list of (i, j)
        Pary kubitów dla bramek RZZ.
    topology_angles : np.ndarray
        Kąty RZZ, jeden na parę.

    Returns
    -------
    QuantumCircuit
    """
    x_vec = np.asarray(x_vec, dtype=float)
    topology_angles = np.asarray(topology_angles, dtype=float)
    n_qubits = len(x_vec)

    if len(topology_angles) != len(topology_pairs):
        raise ValueError(
            f"Liczba kątów topologii ({len(topology_angles)}) "
            f"≠ liczba par ({len(topology_pairs)})."
        )

    angles = np.clip(x_vec, 0.0, 1.0) * (np.pi / 2.0)

    qr = QuantumRegister(n_qubits, 'q')
    qc = QuantumCircuit(qr)

    # Warstwa 1: Ry
    for i in range(n_qubits):
        qc.ry(float(angles[i]), qr[i])

    # Warstwa splątania: RZZ
    for k, (i, j) in enumerate(topology_pairs):
        qc.rzz(float(topology_angles[k]), qr[i], qr[j])

    # Warstwa 2: Ry
    for i in range(n_qubits):
        qc.ry(float(angles[i]), qr[i])

    return qc


# ---------------------------------------------------------------------------
# Kodowanie całego zbioru danych
# ---------------------------------------------------------------------------

def encode_quantum_states(
    data: pd.DataFrame,
    z_features: list[str],
    topology_pairs: list[tuple[int, int]],
    topology_angles: np.ndarray,
    verbose: bool = True,
) -> np.ndarray:
    """
    Koduje wszystkie rekordy jako wektory stanu kwantowego |ψ⟩.

    Parameters
    ----------
    data : pd.DataFrame
        Dane z kolumnami z_features (wartości w [0, 1]).
    z_features : list[str]
        Kolumny znormalizowane ('s_*') – jeden kubit na cechę.
    topology_pairs : list of (i, j)
        Pary kubitów.
    topology_angles : np.ndarray
        Kąty RZZ dla każdej pary.
    verbose : bool
        Czy wyświetlać pasek postępu i statystyki norm.

    Returns
    -------
    Psi : np.ndarray, shape (N, 2^n_qubits)
        Macierz wszystkich wektorów stanu.
    """
    if verbose:
        print("=" * 80)
        print("CZĘŚĆ I: KODOWANIE KWANTOWE")
        print("=" * 80)

    n_qubits = get_n_qubits(z_features)
    topology_angles = np.asarray(topology_angles, dtype=float)

    iterator = tqdm(range(len(data)), desc="Encoding") if verbose else range(len(data))
    state_vectors = []

    for idx in iterator:
        x_vec = data[z_features].iloc[idx].values.astype(float)
        if len(x_vec) != n_qubits:
            raise ValueError(
                f"Rekord {idx}: ma {len(x_vec)} cech, oczekiwano {n_qubits}."
            )
        qc = build_circuit(x_vec, topology_pairs, topology_angles)
        state_vectors.append(Statevector(qc).data)

    Psi = np.array(state_vectors)

    if verbose:
        norms = np.linalg.norm(Psi, axis=1)
        print(f"✓ Kubitów         : {n_qubits}")
        print(f"✓ Cech            : {len(z_features)}")
        print(f"✓ Macierz stanów  : {Psi.shape}")
        print(f"✓ Średnia norma   : {norms.mean():.10f}")
        print(f"✓ Std norm        : {norms.std():.2e}")
        print()

    return Psi
