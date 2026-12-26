"""Champs de candidats : lequel les instituts testent-ils vraiment, à une date ?

Un « champ » (une liste) est l'ensemble EXACT des candidats soumis aux sondés
dans une hypothèse. AUCUNE liste n'est écrite à la main dans ce dépôt (décision
de l'utilisateur, 2026-12-26) : deux faits, tous deux lus sur la page Wikipédia
des sondages, déterminent celles que le site montre, y compris celle de la
PRÉVISION.

1. Les SONDAGES. On regarde les `N_RECENTS` plus récents ; une liste y compte
   pour 1 par sondage qui la teste. À égalité : le plus de sondages au total,
   puis la clé (ordre déterministe).
2. Les RETRAITS OFFICIELS (`data/parsed/retraits_2027.csv`, écrit par
   `sondages.wiki`). Une liste contenant un candidat retiré est écartée dès la
   date du retrait, sans attendre qu'elle sorte des sondages récents.

`champ_du_jour` — la première du classement — est la liste de la prévision. Elle
dépend de la DATE : rejouer une date passée redonne la liste de ce jour-là.

La règle choisit QUELLE liste on regarde, pas SUR QUOI on ajuste : un modèle
utilise tout l'historique des sondages de sa liste.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from model.core.live_dataset import PARSED, _fold

RETRAITS = PARSED.with_name("retraits_2027.csv")

N_RECENTS = 10
N_MAX = 3
MIN_RECENTS = 2   # une liste testée une seule fois n'est pas « la plus testée »
MIN_TOTAL = 3     # seuil de publication de `model/backfill.py`


def cle_champ(noms) -> str:
    """Clé canonique d'un champ : noms folés (accents, casse, tirets), triés."""
    return "|".join(sorted({_fold(n) for n in noms}))


def id_champ(cle: str) -> str:
    """Identifiant court et STABLE d'un champ : sert de nom de fichier, et ne
    change donc pas d'un jour à l'autre pour une même liste."""
    return hashlib.sha1(cle.encode()).hexdigest()[:8]


def champs(raw: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par hypothèse : `scenario_id, notice, date_fin, cle, candidats`."""
    rows = []
    for sid, sub in raw.groupby("scenario_id", sort=False):
        noms = sorted(set(sub["candidat"].astype(str)), key=_fold)
        rows.append({"scenario_id": sid, "notice": sub["notice"].iloc[0],
                     "date_fin": pd.Timestamp(sub["date_fin"].max()),
                     "cle": cle_champ(noms), "candidats": noms})
    return pd.DataFrame(rows, columns=["scenario_id", "notice", "date_fin", "cle", "candidats"])


def charge_retraits(path: Path | None = None) -> dict[str, pd.Timestamp]:
    """{nom folé: date du retrait officiel}. Fichier absent = aucun retrait."""
    path = path or RETRAITS
    if not path.exists():
        return {}
    d = pd.read_csv(path)
    return {_fold(c): pd.Timestamp(j) for c, j in zip(d["candidat"], d["date"])}


def retires_au(as_of, retraits: dict | None = None) -> set[str]:
    """Noms folés des candidats officiellement retirés à la date `as_of`."""
    retraits = charge_retraits() if retraits is None else retraits
    return {c for c, j in retraits.items() if j <= pd.Timestamp(as_of)}


def classement(ch: pd.DataFrame, as_of, n_recents=N_RECENTS, n_max=N_MAX,
               min_recents=MIN_RECENTS, min_total=MIN_TOTAL,
               retraits: dict | None = None) -> list[dict]:
    """Les listes les plus testées parmi les `n_recents` derniers sondages à
    `as_of`, hors listes contenant un candidat retiré."""
    ch = ch[ch["date_fin"] <= pd.Timestamp(as_of)]
    if ch.empty:
        return []
    par_sondage = ch.groupby("notice")["date_fin"].max().reset_index()
    recents = set(par_sondage.sort_values(["date_fin", "notice"])["notice"].tail(n_recents))
    retires = retires_au(as_of, retraits)
    ch = ch[[not (retires & set(c.split("|"))) for c in ch["cle"]]]
    total = ch.groupby("cle")["notice"].nunique()
    rec = ch[ch["notice"].isin(recents)].groupby("cle")["notice"].nunique()
    noms = ch.drop_duplicates("cle").set_index("cle")["candidats"]
    t = pd.DataFrame({"n_recents": rec}).join(total.rename("n_total"))
    t = t[(t["n_recents"] >= min_recents) & (t["n_total"] >= min_total)]
    t = t.reset_index().sort_values(["n_recents", "n_total", "cle"],
                                    ascending=[False, False, True]).head(n_max)
    return [{"cle": r.cle, "id": id_champ(r.cle), "candidats": list(noms[r.cle]),
             "n_recents": int(r.n_recents), "n_total": int(r.n_total)}
            for r in t.itertuples()]


def champ_du_jour(raw: pd.DataFrame, as_of=None, retraits: dict | None = None) -> dict | None:
    """Liste de la prévision à `as_of` (défaut : date du dernier sondage reçu).

    Les planchers du classement tombent si aucune liste ne les atteint (début de
    campagne, lendemain d'un retrait) : une prévision large vaut mieux qu'une
    prévision sur une liste qui n'existe plus."""
    if raw.empty:
        return None
    as_of = raw["date_fin"].max() if as_of is None else as_of
    ch = champs(raw)
    top = (classement(ch, as_of, n_max=1, retraits=retraits)
           or classement(ch, as_of, n_max=1, min_recents=1, min_total=1, retraits=retraits))
    return top[0] if top else None
