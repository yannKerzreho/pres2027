"""Slots et blocs du modèle de LABO `bayesian-nowcast` (hors du site).

Liste FIGÉE au 2026-08-11, écrite à la main : ce modèle a des paramètres par slot
et par bloc, il a besoin d'un vocabulaire fixe. Elle ne détermine RIEN de publié :
la liste des modèles du site vient de `model/core/champs.py`.
"""

from __future__ import annotations

import pandas as pd

from model.core.live_dataset import _fold

# slot -> (bloc, liste de candidats fusionnés). Les alternatives qui ne coexistent
# jamais dans une même hypothèse sont regroupées en un slot unique.
#
# Choix du modèle DE BASE (décidé le 2026-08-09, cf. session de conception) :
# un seul candidat par bloc là où plusieurs personnalités sont testées en
# alternative (Centre, PS-PP, LR, RN) — l'hypothèse actuellement la plus
# probable, PAS une fusion qui dilue des profils de vote différents (Attal et
# Philippe n'ont pas du tout le même niveau). Modéliser explicitement "qui se
# présente" (reports de voix si un candidat change) est un chantier séparé,
# volontairement hors de ce modèle de suivi. Pour changer l'hypothèse
# retenue : modifier UNIQUEMENT la liste ci-dessous, rien d'autre dans le
# code n'a besoin de changer (`map_candidate` référence directement `SLOTS`).
SLOTS = {
    "Arthaud (LO)":        ("gauche_radicale", ["Nathalie Arthaud"]),
    # Poutou (NPA) retiré le 2026-08-11 : il n'est pas candidat. Ses dernières
    # intentions dataient de 2023 (1026 jours avant la dernière mise à jour),
    # ce qui produisait en plus un IC90 faussement étroit — le poids demi-vie
    # de ces sondages était tombé à 1e-19, mais le bruit tiré restait celui,
    # serré, d'un sondage de 1000 personnes (cf. `resample_slot`).
    "Mélenchon (LFI)":     ("gauche_radicale", ["Jean-Luc Mélenchon"]),
    # Ruffin retiré le 2026-08-11, imposé par le filtre de roster exact
    # (`filter_scenarios_by_exact_slots`) : il n'est testé que dans 4 des 86
    # hypothèses disponibles. Le garder rendait le roster introuvable — ZÉRO
    # hypothèse ne testait les 11 slots ensemble, le modèle n'avait plus aucune
    # donnée. Le conserver sans jamais de mesure aurait été pire : le repli à
    # 1 % lui aurait donné une part du simplexe sans qu'aucun sondage ne l'ait
    # mesurée.
    "Roussel (PCF)":       ("gauche", ["Fabien Roussel"]),
    "Glucksmann (PP)":     ("gauche", ["Raphaël Glucksmann"]),          # alternatives écartées : Olivier Faure, François Hollande
    "Tondelier (EELV)":    ("ecologistes", ["Marine Tondelier"]),
    "Philippe (Horizons)": ("centre", ["Édouard Philippe"]),           # alternatives écartées : Gabriel Attal, Sébastien Lecornu, Gérald Darmanin
    "Retailleau (LR)":     ("droite", ["Bruno Retailleau"]),           # alternative écartée : Laurent Wauquiez (jamais testé en pratique)
    "Dupont-Aignan":       ("droite_radicale", ["Nicolas Dupont-Aignan"]),
    "RN":                  ("droite_radicale", ["Marine Le Pen"]),     # alternative écartée : Jordan Bardella (scénario d'inéligibilité)
    "Zemmour (Reconquête)": ("droite_radicale", ["Éric Zemmour"]),
}


# index : nom canonique folé -> (slot, bloc)
_CANDIDATE_INDEX = {}
for slot, (bloc, names) in SLOTS.items():
    for nm in names:
        _CANDIDATE_INDEX[_fold(nm)] = (slot, bloc)
# tokens (dans l'ordre) de chaque nom complet folé, pour le repli nom-de-famille
_CANDIDATE_TOKENS = [(key.split(), val) for key, val in _CANDIDATE_INDEX.items()]


def map_candidate(name: str) -> tuple[str | None, str | None]:
    """Résout un nom brut vers (slot, bloc). Match exact d'abord (nom complet
    folé) ; à défaut, repli **nom de famille** : la source Wikipedia des
    sondages ne publie que le nom de famille en en-tête de colonne ("Le Pen",
    "Dupont-Aignan"), pas le nom complet — on matche si les tokens du nom brut
    sont un SUFFIXE des tokens du nom complet (gère les noms composés)."""
    folded = _fold(name)
    hit = _CANDIDATE_INDEX.get(folded)
    if hit is not None:
        return hit
    toks = folded.split()
    if not toks:
        return (None, None)
    matches = {val for full_toks, val in _CANDIDATE_TOKENS if full_toks[-len(toks):] == toks}
    return matches.pop() if len(matches) == 1 else (None, None)


def projette_slots(raw: pd.DataFrame) -> pd.DataFrame:
    """Colonnes `slot`/`bloc` de ce modèle, à partir du nom publié."""
    if "candidat" not in raw.columns:
        return raw
    raw = raw.copy()
    sb = [map_candidate(c) for c in raw["candidat"]]
    raw["slot"] = pd.Series([x[0] for x in sb], index=raw.index, dtype=object)
    raw["bloc"] = pd.Series([x[1] for x in sb], index=raw.index, dtype=object)
    return raw
