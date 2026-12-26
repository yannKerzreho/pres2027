"""Champs de candidats : lequel les instituts testent-ils vraiment, à une date ?

Un « champ » (une liste) est l'ensemble EXACT des candidats soumis aux sondés
dans une hypothèse. AUCUNE liste n'est écrite à la main dans ce dépôt (décision
de l'utilisateur, 2026-12-26) : deux faits, tous deux lus sur la page Wikipédia
des sondages, déterminent celles que le site montre, y compris celle de la
PRÉVISION.

1. Les SONDAGES, comptés par CANDIDAT et non par liste. Un candidat est « en
   course » s'il est testé dans au moins `PART_PRESENCE` des `N_RECENTS` derniers
   sondages. La liste de la prévision (`champ_du_jour`) est celle qui en oublie le
   moins ; à égalité, la plus testée.
2. Les RETRAITS OFFICIELS (`data/parsed/retraits_2027.csv`, écrit par
   `sondages.wiki`). Une liste contenant un candidat retiré est écartée dès la
   date du retrait, sans attendre qu'elle sorte des sondages récents.

Pourquoi pas « la liste la plus testée » tout court : essayé et publié quelques
heures le 2026-12-26, la prévision sortait SANS Lisnard, pourtant testé dans 10
des 10 derniers sondages et monté de 7 à 17 % en deux mois. Les grandes listes
s'éparpillent en variantes (avec ou sans Riner, Polony, Villepin), une petite se
répète à l'identique et gagne. Le seuil de 70 % : à 50 %, les candidats testés
une fois sur deux entrent et sortent (16 changements de liste en 2026 contre 12,
et 15 dates sur 54 reposant sur un seul sondage contre 4).

`classement` (listes exactes les plus testées) ne sert plus qu'à choisir les
AUTRES courbes du site. Tout dépend de la DATE : rejouer une date passée redonne
la liste de ce jour-là.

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
N_MAX = 3         # listes affichées, celle de la prévision comprise
PART_PRESENCE = 0.7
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
                                    ascending=[False, False, True])
    t = t if n_max is None else t.head(n_max)
    return [{"cle": r.cle, "id": id_champ(r.cle), "candidats": list(noms[r.cle]),
             "n_recents": int(r.n_recents), "n_total": int(r.n_total)}
            for r in t.itertuples()]


def presence(ch: pd.DataFrame, as_of, n_recents=N_RECENTS,
             retraits: dict | None = None) -> tuple[dict[str, int], int]:
    """({nom folé: nombre de sondages récents qui le testent}, nombre de sondages
    récents). Au moins une hypothèse du sondage suffit ; candidats retirés exclus."""
    ch = ch[ch["date_fin"] <= pd.Timestamp(as_of)]
    recents = (ch.groupby("notice")["date_fin"].max().reset_index()
               .sort_values(["date_fin", "notice"])["notice"].tail(n_recents))
    retires = retires_au(as_of, retraits)
    n: dict[str, int] = {}
    for _, g in ch[ch["notice"].isin(set(recents))].groupby("notice"):
        for c in {c for cle in g["cle"] for c in cle.split("|")} - retires:
            n[c] = n.get(c, 0) + 1
    return n, len(recents)


def champ_du_jour(raw: pd.DataFrame, as_of=None, retraits: dict | None = None,
                  ch: pd.DataFrame | None = None) -> dict | None:
    """Liste de la prévision à `as_of` (défaut : date du dernier sondage reçu) :
    celle des sondages récents qui oublie le moins de candidats en course, puis la
    plus testée. AUCUN plancher de sondages : une prévision large vaut mieux
    qu'une prévision étroite à laquelle il manque un candidat."""
    if raw.empty:
        return None
    as_of = raw["date_fin"].max() if as_of is None else as_of
    ch = champs(raw) if ch is None else ch
    n, total = presence(ch, as_of, retraits=retraits)
    en_course = {c for c, k in n.items() if k >= PART_PRESENCE * total}
    listes = classement(ch, as_of, n_max=None, min_recents=1, min_total=1, retraits=retraits)
    # tri stable : à manquants égaux, l'ordre du classement (la plus testée) reste
    return min(listes, key=lambda x: len(en_course - set(x["cle"].split("|"))), default=None)


def listes_affichees(raw: pd.DataFrame, as_of, retraits: dict | None = None,
                     ch: pd.DataFrame | None = None) -> list[dict]:
    """La liste de la prévision, puis les plus testées des autres."""
    ch = champs(raw) if ch is None else ch
    tete = champ_du_jour(raw, as_of, retraits, ch)
    if tete is None:
        return []
    autres = [x for x in classement(ch, as_of, retraits=retraits) if x["cle"] != tete["cle"]]
    return [tete, *autres[:N_MAX - 1]]
