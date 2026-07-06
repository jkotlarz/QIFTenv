"""
qift.data  –  Part 0: Wczytywanie danych i preprocessing
==========================================================
Wczytuje dane z jednego pliku CSV.
Użytkownik wskazuje kolumny do analizy (features) przez parametr lub interaktywnie.
Tworzy zmienne pochodne (log-transformacje) i skaluje cechy min-max.
Przypisuje klasy województwom (tryb 'manual' lub 'auto').
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


# ---------------------------------------------------------------------------
# Narzędzia tekstowe
# ---------------------------------------------------------------------------

def normalize_text(x: str) -> str:
    """Lowercase + usunięcie polskich znaków diakrytycznych."""
    x = str(x).strip().lower()
    for old, new in {
        'ą': 'a', 'ć': 'c', 'ę': 'e', 'ł': 'l', 'ń': 'n',
        'ó': 'o', 'ś': 's', 'ź': 'z', 'ż': 'z'
    }.items():
        x = x.replace(old, new)
    return x


# ---------------------------------------------------------------------------
# Walidacja konfiguracji klas
# ---------------------------------------------------------------------------

def validate_class_definition(class_definition: dict) -> None:
    """
    Sprawdza poprawność class_definition.
    Rzuca ValueError przy błędach.
    """
    if not class_definition:
        raise ValueError("CONFIG['class_definition'] jest puste – zdefiniuj co najmniej jedną klasę.")
    catch_all_ids = []
    for cid, cdef in class_definition.items():
        if not isinstance(cid, int):
            raise ValueError(f"Klucze class_definition muszą być int-ami, znaleziono: {type(cid)}")
        if 'label' not in cdef:
            raise ValueError(f"Klasa {cid} nie ma pola 'label'.")
        if 'voivodeships' not in cdef:
            raise ValueError(f"Klasa {cid} nie ma pola 'voivodeships'.")
        if len(cdef['voivodeships']) == 0:
            catch_all_ids.append(cid)
    if len(catch_all_ids) > 1:
        raise ValueError(
            f"Co najwyżej jedna klasa może mieć pustą listę voivodeships (catch-all). "
            f"Znaleziono {len(catch_all_ids)} takie klasy: {catch_all_ids}"
        )


# ---------------------------------------------------------------------------
# Wybór kolumn (features)
# ---------------------------------------------------------------------------

def select_features(
    df: pd.DataFrame,
    features: list[str] | None = None,
    exclude_cols: list[str] | None = None,
    numeric_only: bool = True,
) -> list[str]:
    """
    Zwraca listę nazw kolumn do analizy kwantowej.

    Priorytety:
      1. Jeśli `features` podane → walidacja i zwrot.
      2. Jeśli `features` = None → wszystkie kolumny numeryczne
         (z wyłączeniem `exclude_cols`).

    Parameters
    ----------
    df : pd.DataFrame
        Wczytany zbiór danych.
    features : list[str] | None
        Jawna lista kolumn do analizy. None = automatyczny wybór.
    exclude_cols : list[str] | None
        Kolumny do wykluczenia przy automatycznym wyborze.
        Domyślnie wyklucza metadane: year, *code*, *id*, *label*, *name*, *norm*.
    numeric_only : bool
        Czy przy auto-wyborze brać tylko kolumny numeryczne.

    Returns
    -------
    list[str]  – lista kolumn zatwierdzonych do kodowania kubitów.
    """
    DEFAULT_EXCLUDE = {
        'year', 'voivodeship_code', 'voivodeship_name', 'voivodeship_name_norm',
        'class_id', 'class_label',
    }
    print(df.columns)
    if features is not None:
        missing = [c for c in features if c not in df.columns]
        if missing:
            raise ValueError(f"Następujące kolumny nie istnieją w danych: {missing}")
        return list(features)

    # Automatyczny wybór
    exclude = set(DEFAULT_EXCLUDE)
    if exclude_cols:
        exclude.update(exclude_cols)

    candidates = [
        c for c in df.columns
        if c not in exclude
        and (not numeric_only or pd.api.types.is_numeric_dtype(df[c]))
        and not any(kw in c.lower() for kw in ('_code', '_id', '_label', '_name', '_norm'))
    ]
    if not candidates:
        raise ValueError(
            "Brak kandydatów do auto-wyboru cech. "
            "Podaj features explicite lub sprawdź dane wejściowe."
        )
    return candidates


# ---------------------------------------------------------------------------
# Zmienne pochodne
# ---------------------------------------------------------------------------

_DERIVED_SPECS = [
    # (nowa_kolumna, wyrażenie_lambda_na_df, wymaga_kolumn)
    ('env_invest_share_gdp',
     lambda d: d['env_invest_total_thousand_pln'] / (d['gdp_total_mln_pln'] * 1000.0),
     ['env_invest_total_thousand_pln', 'gdp_total_mln_pln']),
    ('log_env_invest_total',
     lambda d: np.log(d['env_invest_total_thousand_pln'] + 1.0),
     ['env_invest_total_thousand_pln']),
    ('log_env_invest_share_gdp',
     lambda d: np.log(d['env_invest_share_gdp'] + 1e-9),
     ['env_invest_share_gdp']),
    ('log_gdp_per_capita',
     lambda d: np.log(d['gdp_per_capita_pln']),
     ['gdp_per_capita_pln']),
    ('log_population',
     lambda d: np.log(d['population_total']),
     ['population_total']),
    ('log_forest_area',
     lambda d: np.log(d['forest_area_total_ha']),
     ['forest_area_total_ha']),
]


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Dodaje zmienne pochodne (log-transformacje itp.), jeśli istnieją kolumny źródłowe.
    Bezpieczne: pomija kolumnę jeśli brak wymaganych kolumn źródłowych.
    """
    df = df.copy()
    for col_name, expr, required in _DERIVED_SPECS:
        if col_name not in df.columns and all(r in df.columns for r in required):
            try:
                df[col_name] = expr(df)
            except Exception:
                pass  # milczące pominięcie
    return df


# ---------------------------------------------------------------------------
# Skalowanie min-max
# ---------------------------------------------------------------------------

def minmax_scale_features(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """
    Skaluje kolumny `features` do [0, 1] i zapisuje jako 's_<nazwa>'.

    Returns
    -------
    df           – kopia DataFrame z nowymi kolumnami 's_*'
    z_features   – lista nazw kolumn po skalowaniu
    """
    df = df.copy()
    z_features = []
    for col in features:
        x_min, x_max = df[col].min(), df[col].max()
        if np.isnan(x_min) or np.isnan(x_max) or x_max == x_min:
            df[f"s_{col}"] = 0.0
        else:
            df[f"s_{col}"] = (df[col] - x_min) / (x_max - x_min)
        z_features.append(f"s_{col}")
    return df, z_features


# ---------------------------------------------------------------------------
# Przypisanie klas (manual)
# ---------------------------------------------------------------------------

def _assign_classes(data: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Przypisuje class_id i class_label na podstawie config['class_definition'].
    """
    class_def = config['class_definition']
    name_to_cid: dict[str, int] = {}
    cid_to_label: dict[int, str] = {}
    catch_all_id: int | None = None

    for cid, cdef in sorted(class_def.items()):
        cid_to_label[cid] = cdef['label']
        if len(cdef['voivodeships']) == 0:
            catch_all_id = cid
        else:
            for vname in cdef['voivodeships']:
                norm = normalize_text(vname)
                if norm in name_to_cid:
                    raise ValueError(
                        f"Województwo '{vname}' przypisane do więcej niż jednej klasy."
                    )
                name_to_cid[norm] = cid

    data = data.copy()
    data['voivodeship_name_norm'] = data['voivodeship_name'].astype(str).apply(normalize_text)
    data['class_id'] = data['voivodeship_name_norm'].map(name_to_cid)

    if catch_all_id is not None:
        data['class_id'] = data['class_id'].fillna(catch_all_id).astype(int)
    else:
        n_before = len(data)
        data = data.dropna(subset=['class_id']).copy()
        data['class_id'] = data['class_id'].astype(int)
        n_dropped = n_before - len(data)
        if n_dropped > 0:
            print(f"⚠ Usunięto {n_dropped} wierszy województw nieprzypisanych do żadnej klasy.")

    data['class_label'] = data['class_id'].map(cid_to_label)

    # Raport
    n_classes = len(class_def)
    print("=" * 80)
    print(f"PRZYPISANIE KLAS ({n_classes} klas)")
    print("=" * 80)
    for cid in sorted(cid_to_label):
        sub = data[data['class_id'] == cid]
        vois = ", ".join(sorted(sub['voivodeship_name'].drop_duplicates().tolist()))
        tag = " [catch-all]" if cid == catch_all_id else ""
        print(f"  • Klasa {cid} [{cid_to_label[cid]}]{tag}: {vois}")
    print()
    return data


def auto_assign_classes(data: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Automatycznie definiuje klasy metodą KMeans na wybranych cechach.
    """
    n_classes = int(config.get('auto_n_classes', 3))
    features = config.get('auto_class_features', config['features'])

    use_cols = [f's_{c}' if f's_{c}' in data.columns else c for c in features]
    missing = [c for c in use_cols if c not in data.columns]
    if missing:
        raise ValueError(f"Brak kolumn do auto-klasyfikacji: {missing}")

    region_profile = (
        data.groupby(['voivodeship_code', 'voivodeship_name'], as_index=False)[use_cols].mean()
    )
    X = region_profile[use_cols].to_numpy(dtype=float)
    if len(region_profile) < n_classes:
        raise ValueError(
            f"Liczba województw ({len(region_profile)}) jest mniejsza niż auto_n_classes ({n_classes})"
        )

    km = KMeans(n_clusters=n_classes, random_state=42, n_init=20)
    region_profile['class_id'] = km.fit_predict(X)
    class_labels = {cid: f'auto_class_{cid}' for cid in sorted(region_profile['class_id'].unique())}
    region_to_class = region_profile.set_index('voivodeship_code')['class_id'].to_dict()

    data = data.copy()
    data['class_id'] = data['voivodeship_code'].map(region_to_class).astype(int)
    data['class_label'] = data['class_id'].map(class_labels)
    data['voivodeship_name_norm'] = data['voivodeship_name'].astype(str).apply(normalize_text)

    print("=" * 80)
    print(f"AUTO-PRZYPISANIE KLAS (KMeans, n_classes={n_classes})")
    print("=" * 80)
    for cid in sorted(class_labels):
        sub = data[data['class_id'] == cid]
        vois = ", ".join(sorted(sub['voivodeship_name'].drop_duplicates().tolist()))
        print(f"  • Klasa {cid} [{class_labels[cid]}]: {vois}")
    print()
    return data


# ---------------------------------------------------------------------------
# Główna funkcja wczytywania
# ---------------------------------------------------------------------------

def load_data(
    csv_path: str,
    config: dict,
    features: list[str] | None = None,
    exclude_cols: list[str] | None = None,
    sep: str = '\t',
    encoding: str = 'utf-8',
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """
    Wczytuje dane z jednego pliku CSV, tworzy zmienne pochodne,
    skaluje cechy i przypisuje klasy.

    Parameters
    ----------
    csv_path : str
        Ścieżka do pliku CSV z danymi (jeden plik zawierający wszystkie kolumny).
    config : dict
        Słownik konfiguracyjny (patrz example_usage.py).
    features : list[str] | None
        Lista kolumn do kodowania kwantowego.
        Jeśli None → auto-wybór kolumn numerycznych (z wyłączeniem metadanych).
    exclude_cols : list[str] | None
        Dodatkowe kolumny do wykluczenia przy auto-wyborze.
    sep : str
        Separator CSV (domyślnie ',').
    encoding : str
        Kodowanie pliku (domyślnie 'utf-8').

    Returns
    -------
    data       – pd.DataFrame z kolumnami class_id / class_label / s_*
    features   – lista wybranych kolumn (surowe nazwy)
    z_features – lista kolumn po skalowaniu ('s_*')
    """
    print("=" * 80)
    print("KROK 1: WCZYTANIE DANYCH")
    print("=" * 80)

    if config.get('class_assignment_mode', 'manual') == 'manual':
        validate_class_definition(config['class_definition'])

    # --- wczytanie ---
    df = pd.read_csv(csv_path, sep=sep, encoding=encoding)
    print(f"✓ Wczytano plik: {csv_path}  ({len(df)} wierszy, {len(df.columns)} kolumn)")

    # Konwersja typów metadanych
    if 'year' in df.columns:
        df['year'] = df['year'].astype(int)
    if 'voivodeship_code' in df.columns:
        df['voivodeship_code'] = df['voivodeship_code'].astype(str)

    # --- zmienne pochodne ---
    df = add_derived_columns(df)

    # --- wybór cech ---
    # Priorytet: config['features'] → argument features → auto
    raw_features = features or config.get('features') or None
    raw_features = select_features(df, raw_features, exclude_cols)
    print(f"✓ Wybrane cechy ({len(raw_features)}): {raw_features}")

    # Zaktualizuj config, żeby dalsze moduły wiedziały co używamy
    config = {**config, 'features': raw_features}

    # --- skalowanie ---
    df, z_features = minmax_scale_features(df, raw_features)
    df = df.dropna(subset=z_features).copy().reset_index(drop=True)

    # --- przypisanie klas ---
    if config.get('class_assignment_mode', 'manual') == 'auto':
        df = auto_assign_classes(df, config)
    else:
        df = _assign_classes(df, config)

    print(f"✓ Obserwacji po filtracji: {len(df)}")
    print(f"✓ Zakres lat: {df['year'].min()}–{df['year'].max()}" if 'year' in df.columns else "")
    print(f"✓ Województw: {df['voivodeship_code'].nunique()}" if 'voivodeship_code' in df.columns else "")
    print(f"✓ Klas: {df['class_id'].nunique()}")
    print()

    return df, raw_features, z_features


# ---------------------------------------------------------------------------
# Eksport TSV z danymi do analizy (helper)
# ---------------------------------------------------------------------------

def export_analysis_tsv(
    data: pd.DataFrame,
    features: list[str],
    z_features: list[str],
    path: str = 'output/qift_input_data.tsv',
) -> None:
    """
    Zapisuje dane wejściowe (metadane + cechy + s_*) do pliku TSV.
    """
    import os
    os.makedirs('output', exist_ok=True)
    meta_cols = ['year', 'voivodeship_code', 'voivodeship_name', 'class_id', 'class_label']
    cols = [c for c in meta_cols if c in data.columns] + \
           [c for c in features if c in data.columns] + \
           [c for c in z_features if c in data.columns]
    data[cols].to_csv(path, sep='\t', index=False, encoding='utf-8')
    print(f"✓ Zapisano dane do: {path}")
