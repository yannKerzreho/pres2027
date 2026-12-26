"""Courbes gp-pooling par LISTE de candidats : les champs les plus testés.

    python -m model.listes                  # aujourd'hui
    python -m model.listes --as-of 2026-10-01

Pourquoi
--------
`gp-pooling` n'étudie qu'UNE liste, celle du jour : deux champs différents ne
mesurent pas la même quantité. Les instituts en testent d'autres, aussi souvent.
Ce module ajuste le MÊME modèle sur chacune des listes les plus testées, pour que
le lecteur voie aussi ces mesures-là.

La règle de sélection (10 derniers sondages, retraits officiels) et la définition
d'une liste sont dans `model/core/champs.py`. La première est toujours celle de la
prévision, les suivantes sont les plus testées des autres.

Sorties (`docs/data/gp-listes/`)
-------------------------------
- `listes.json` : le classement du jour, la règle, et l'historique des entrées et
  sorties du classement (recalculé à chaque passage sur les dates de sondage —
  rien à mémoriser, comme le rejeu de `model/run.py`).
- `<id>.json` : une courbe par liste retenue (trajectoire lissée + sondages),
  sauf la liste de la prévision, dont la courbe est le snapshot `gp-pooling`,
  SANS prévision au scrutin ni archive datée — la trajectoire lissée d'aujourd'hui
  contient déjà toute la courbe. Les fichiers des listes sorties du classement sont
  supprimés : le dossier ne grossit pas avec le temps.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd

from model.core.base import SITE_DATA
from model.core.champs import (  # noqa: F401  (réexportés)
    MIN_RECENTS, MIN_TOTAL, N_MAX, N_RECENTS, PART_PRESENCE, champ_du_jour, champs,
    charge_retraits, classement, cle_champ, id_champ, listes_affichees, presence,
)
from model.core.live_dataset import _fold, load_raw_polls
from model.models.gp_pooling.model import GPPooling

DOSSIER = "gp-listes"
# Premier jour où l'on calcule le classement pour l'historique des entrées et
# sorties : même borne que les courbes publiées (`model/backfill.py`).
DEPUIS = "2026-01-01"


def historique(ch: pd.DataFrame, as_of, depuis=DEPUIS, retraits=None) -> tuple[list[dict], dict]:
    """Entrées et sorties du classement, évaluées à chaque date de sondage.

    Le classement ne change qu'à l'arrivée d'un sondage ou au retrait d'un
    candidat : ces dates suffisent. Renvoie `(evenements, entree_courante)` où `entree_courante[cle]`
    est la date de la DERNIÈRE entrée de chaque liste présente aujourd'hui."""
    retraits = charge_retraits() if retraits is None else retraits
    jours = sorted({d for d in [*ch["date_fin"], *retraits.values()] if pd.Timestamp(depuis) <= d <= pd.Timestamp(as_of)})
    jours.append(pd.Timestamp(as_of))
    precedent: dict[str, dict] = {}
    evenements, entree = [], {}
    for j in jours:
        courant = {x["cle"]: x for x in listes_affichees(ch, j, retraits, ch)}
        jour = str(j.date())
        for cle in courant.keys() - precedent.keys():
            evenements.append({"date": jour, "type": "entree", "id": id_champ(cle),
                               "candidats": courant[cle]["candidats"]})
            entree[cle] = jour
        for cle in precedent.keys() - courant.keys():
            evenements.append({"date": jour, "type": "sortie", "id": id_champ(cle),
                               "candidats": precedent[cle]["candidats"]})
            entree.pop(cle, None)
        precedent = courant
    # dédoublonne le dernier jour s'il coïncide avec une date de sondage
    vus, uniques = set(), []
    for e in evenements:
        k = (e["date"], e["type"], e["id"])
        if k not in vus:
            vus.add(k); uniques.append(e)
    return uniques, entree


# --- libellés -----------------------------------------------------------------
def libelle_liste(candidats: list[str], reference: list[str] | None) -> str:
    """Comment la liste diffère de celle de la prévision (« avec Attal, sans
    Philippe ») — c'est ce qui distingue les listes à l'œil, pas leurs 10 noms."""
    if reference is None:
        return ", ".join(candidats)
    a = {_fold(c): c for c in candidats}
    r = {_fold(c): c for c in reference}
    plus = [a[k] for k in sorted(a.keys() - r.keys())]
    moins = [r[k] for k in sorted(r.keys() - a.keys())]
    if not plus and not moins:
        return "liste de la prévision"
    morceaux = (["avec " + ", ".join(plus)] if plus else []) + \
               (["sans " + ", ".join(moins)] if moins else [])
    return ", ".join(morceaux)


# --- ajustement ---------------------------------------------------------------
class GPListe(GPPooling):
    """`gp-pooling` à l'identique, sur une liste FIXÉE. Non enregistré : il n'a ni
    prévision publiée ni archive datée, seulement une courbe."""

    def __init__(self, cle: str, candidats: list[str]):
        self.cle = cle
        self.candidats = candidats
        self.id = f"{DOSSIER}/{id_champ(cle)}"

    def cle_liste(self, raw_polls, as_of=None) -> str:
        return self.cle


def courbe(raw: pd.DataFrame, entree: dict, as_of: str) -> dict:
    mdl = GPListe(entree["cle"], entree["candidats"])
    mdl.load_artifacts()
    used = mdl.used_polls(raw)
    nc = mdl.nowcast(raw, as_of)
    return {
        "id": entree["id"], "cle": entree["cle"], "as_of": as_of,
        "candidats": entree["candidats"],
        "n_sondages": int(used["notice"].nunique()),
        "instituts": sorted(used["institut"].unique().tolist()),
        "nowcast": nc.summary(),
        "trajectoire": nc.trajectoire,
        "polls": mdl.display_polls(used),
    }


def produire(raw: pd.DataFrame, as_of: str, dossier: Path | None = None) -> dict:
    """Écrit `listes.json` et une courbe par liste retenue ; renvoie le manifeste."""
    dossier = dossier or SITE_DATA / DOSSIER
    dossier.mkdir(parents=True, exist_ok=True)
    raw = raw[raw["date_fin"] <= pd.Timestamp(as_of)]
    ch = champs(raw)
    top = listes_affichees(raw, as_of, ch=ch)
    evenements, depuis = historique(ch, as_of)
    ref, ref_noms = (top[0]["cle"], top[0]["candidats"]) if top else (None, None)
    n_presence, _ = presence(ch, as_of)
    nom = {_fold(c): c for noms in ch["candidats"] for c in noms}

    listes, gardes = [], {"listes.json"}
    for rang, e in enumerate(top, 1):
        est_ref = e["cle"] == ref
        info = {**e, "rang": rang, "reference": est_ref,
                "libelle": libelle_liste(e["candidats"], ref_noms),
                "dans_le_classement_depuis": depuis.get(e["cle"])}
        if est_ref:
            # La liste de la prévision EST `gp-pooling` : même champ, même
            # modèle, même courbe au bruit de Monte-Carlo près (~0,1 pt). Le
            # front a déjà son snapshot en main ; l'écrire une seconde fois
            # doublerait un fichier réécrit chaque jour, pour rien.
            info["fichier"] = None
        else:
            c = courbe(raw, e, as_of)
            (dossier / f"{e['id']}.json").write_text(json.dumps(c, ensure_ascii=False))
            gardes.add(f"{e['id']}.json")
            info["fichier"] = f"{DOSSIER}/{e['id']}.json"
            info["n_sondages_ajustes"] = c["n_sondages"]
        listes.append(info)
    for e in evenements:
        e["libelle"] = libelle_liste(e["candidats"], ref_noms)
    # Le dossier ne garde que les courbes du classement du jour.
    for f in dossier.glob("*.json"):
        if f.name not in gardes:
            f.unlink()

    manifeste = {
        "as_of": as_of, "genere_le": date.today().isoformat(),
        "regle": {"n_recents": N_RECENTS, "n_max": N_MAX, "min_recents": MIN_RECENTS,
                  "min_total": MIN_TOTAL,
                  "part_presence": PART_PRESENCE,
                  "champ": "ensemble exact des candidats testés dans l'hypothèse"},
        # sondages récents testant chaque candidat (au moins une hypothèse)
        "presence": {nom[c]: k for c, k in sorted(n_presence.items(), key=lambda x: (-x[1], x[0]))},
        "retraits": {c: str(j.date()) for c, j in charge_retraits().items()
                     if j <= pd.Timestamp(as_of)},
        "reference": {"cle": ref, "id": id_champ(ref) if ref else None,
                      "candidats": ref_noms},
        "listes": listes,
        "evenements": evenements,
    }
    (dossier / "listes.json").write_text(json.dumps(manifeste, ensure_ascii=False, indent=1))
    return manifeste


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default=None)
    args = ap.parse_args()
    as_of = args.as_of or date.today().isoformat()
    m = produire(load_raw_polls(as_of=as_of), as_of)
    for x in m["listes"]:
        print(f"#{x['rang']} {x['libelle']} : {x['n_recents']}/{N_RECENTS} récents, "
              f"{x['n_total']} au total -> {x['fichier']}")
    print(f"{len(m['evenements'])} entrée(s)/sortie(s) depuis {DEPUIS}")


if __name__ == "__main__":
    main()
