"""Phase 3 — mise en forme des sondages 2027 pour le modèle live.

Transforme `data/parsed/intentions_2027_wiki.csv` (sortie de `sondages.wiki`,
source primaire — cf. son docstring) en observations exploitables par le
modèle bayésien :

  - **canonicalisation** des noms (accents / traits d'union hétérogènes) ;
  - AUCUNE liste de candidats ici : `slot` est le nom tel que publié, et la liste
    étudiée se déduit des sondages et des retraits (cf. `model/core/champs.py`) ;
  - agrégation par (sondage × hypothèse) puis moyenne par sondage → un vecteur de
    parts par slot et par sondage ;
  - calcul de l'horizon (jours avant le 1er tour du 18 avril 2027).

Le regroupement en slots et blocs politiques n'existe plus que dans le modèle de
labo `bayesian_nowcast` (`slots.py`), hors du site.
"""

from __future__ import annotations

import hashlib
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

PARSED = Path(__file__).resolve().parents[2] / "data" / "parsed" / "intentions_2027_wiki.csv"
ELECTION_T1 = pd.Timestamp("2027-04-18")


def _fold(s: str) -> str:
    """Clé insensible aux accents / casse / traits d'union pour apparier les noms."""
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower().replace("-", " ").replace(".", " ")
    return " ".join(s.split())


def load_live_observations(path: Path | None = None,
                           tour: str = "Premier tour",
                           as_of: str | None = None) -> pd.DataFrame:
    """Raccourci : sondages bruts -> agrégés en slots (compat)."""
    return aggregate_to_slots(load_raw_polls(path, tour, as_of))


def load_raw_polls(path: Path | None = None, tour: str = "Premier tour",
                   as_of: str | None = None) -> pd.DataFrame:
    """Sondages 2027 **bruts et riches** passés aux modèles : niveau candidat, avec
    institut, commanditaire, echantillon, methode, hypothese, date_fin et horizon.

    On ne fusionne PAS les slots ici : un modèle peut avoir besoin de l'info brute
    (taille d'échantillon, institut, méthode, candidat exact, hypothèse) pour son
    propre algorithme. L'agrégation en slots est un helper séparé (`aggregate_to_slots`).

    as_of : ne garde que les sondages terminés à cette date ou avant (backfill)."""
    df = pd.read_csv(path or PARSED)
    df = df[df["tour"] == tour].copy()
    # date_fin manquante -> repli sur date_notice (cf. sondages/schema.py : "repli
    # fiable"), sinon une bonne partie des sondages wiki (terrain non détaillé)
    # serait perdue faute de date exploitable.
    date_fin = pd.to_datetime(df["date_fin"], errors="coerce")
    date_notice = pd.to_datetime(df.get("date_notice"), errors="coerce")
    df["date_fin"] = date_fin.fillna(date_notice)
    if as_of is not None:
        df = df[df["date_fin"] <= pd.Timestamp(as_of)]
    df["horizon"] = (ELECTION_T1 - df["date_fin"]).dt.days
    df = df[df["horizon"].notna() & (df["horizon"] >= 0)]
    # `slot` = vocabulaire d'affichage : le nom publié, un candidat = un slot.
    df["slot"] = df["candidat"]
    # identifiant stable du scénario testé (institut × date × hypothèse) : un
    # modèle qui veut raisonner par scénario (masque de présence/absence des
    # candidats, reports de voix...) fait un simple groupby("scenario_id")
    # au lieu de reconstruire une clé composite à partir de plusieurs colonnes.
    # `fillna` AVANT `astype(str)`, et pas seulement par confort : un sondage à
    # champ unique n'a pas d'hypothèse nommée (`hypothese` = NaN, cf. le même
    # repli "__unique__" dans `aggregate_to_slots`). Avec la dtype `str` de
    # pandas >= 3, `astype(str)` PROPAGE la valeur manquante au lieu de produire
    # la chaîne "nan" comme en pandas 2 ; la concaténation rendait alors NaN et
    # `s.encode()` levait `AttributeError: 'float' object has no attribute
    # 'encode'` — le job quotidien tombait dès qu'un sondage sans hypothèse
    # nommée entrait dans le lot. `date_fin` est garanti non-NaT ici (filtré
    # juste au-dessus par `horizon`).
    scenario_key = (df["institut"].fillna("?").astype(str)
                    + "|" + df["date_fin"].astype(str)
                    + "|" + df["hypothese"].fillna("__unique__").astype(str))
    df["scenario_id"] = scenario_key.apply(lambda s: hashlib.sha1(s.encode()).hexdigest()[:12])
    return df.reset_index(drop=True)


def aggregate_to_slots(raw: pd.DataFrame) -> pd.DataFrame:
    """Helper PARTAGÉ (optionnel) : agrège les sondages bruts en un vecteur de
    parts par slot et par (sondage, hypothèse). Les modèles qui veulent le
    niveau slot appellent ceci ; les autres travaillent directement sur `raw`.

    Un même sondage teste souvent PLUSIEURS hypothèses de champ (variante_1,
    variante_2... — Attal *ou* Philippe, avec ou sans Villepin/Ruffin...),
    chacune sommant à ~100% en interne mais sur un ensemble de candidats
    DIFFÉRENT. Deux approches essayées et rejetées (session du 2026-08-09) :
    moyenner candidat par candidat gonfle la somme totale (mesuré à 104% sur
    Elabe 9-10 juillet 2026, un candidat testé dans peu d'hypothèses ressort
    gonflé, conditionné à l'absence de son alternative) ; ne garder que la
    "meilleure" hypothèse (couverture maximale du roster) PERD des candidats
    entiers testés seulement dans une hypothèse minoritaire — mesuré à 0/3
    sondages retenus pour Ruffin, pourtant bien testé 3 fois, alors qu'un
    concurrent couvrant 1 slot de plus gagnait systématiquement le
    départage. On garde donc TOUTES les hypothèses comme autant
    d'observations SÉPARÉES du même sondage (même date, delta_t=0 — déjà géré
    par le SSM comme deux nœuds au même jour) : chacune sature déjà
    `poll_plan`/le padding conçus pour une observation partielle du champ, pas
    besoin d'inventer un mécanisme dédié. Pour ne pas laisser un sondage à N
    hypothèses peser N fois plus qu'un sondage à 1 hypothèse dans le filtre
    (mesures fortement corrélées, même terrain — vérifié : la part RN varie de
    <1pt d'une hypothèse à l'autre du même sondage), `n_hypotheses` est
    exposé pour que le consommateur déflate l'échantillon effectif
    (`echantillon / n_hypotheses`, cf. `NowcastData.from_dataframe`)."""
    df = raw[raw["slot"].notna()].copy()
    if "notice_url" not in df.columns:            # compat si champ absent
        df["notice_url"] = None
    if "bloc" not in df.columns:                  # labo seulement (bayesian_nowcast)
        df["bloc"] = None
    df["hypothese"] = df["hypothese"].fillna("__unique__")

    # somme par (sondage, hypothèse, slot) — fusionne, au sein d'une même
    # hypothèse, plusieurs lignes candidat qui retomberaient sur le même slot.
    #
    # `dropna=False` est ESSENTIEL : par défaut pandas supprime les groupes dont
    # une clé vaut NaN. `notice_url` est facultative (Wikipedia ne donne pas
    # toujours le lien de notice) — sans cette option, un sondage sans URL
    # disparaîtrait de TOUS les modèles sans le moindre message, et le compte
    # affiché sur le site serait faux. Reproduit en test.
    g = (df.groupby(["notice", "notice_url", "institut", "date_fin", "echantillon",
                     "hypothese", "slot", "bloc"], dropna=False)["intention"]
           .sum().reset_index())
    g["n_hypotheses"] = g.groupby("notice")["hypothese"].transform("nunique")

    obs = g.rename(columns={"intention": "part"})
    obs["horizon"] = (ELECTION_T1 - pd.to_datetime(obs["date_fin"], errors="coerce")).dt.days
    obs["echantillon"] = obs["echantillon"].fillna(obs["echantillon"].median())
    return obs.reset_index(drop=True)


if __name__ == "__main__":
    obs = load_live_observations()
    print(f"{obs['notice'].nunique()} sondages, {len(obs)} observations slot×sondage")
    print("\nMoyenne des parts par slot (brut, non débiaisé) :")
    m = obs.groupby("slot")["part"].agg(["mean", "count"]).sort_values("mean", ascending=False)
    print(m.round(1).to_string())
    print(f"\nHorizons (jours avant T1) : {obs['horizon'].min()} → {obs['horizon'].max()}")
