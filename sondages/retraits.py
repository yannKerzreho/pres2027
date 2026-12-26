"""Retraits OFFICIELS de candidature, lus sur la page Wikipédia des sondages.

Les contributeurs intercalent dans les tableaux des lignes d'événements datées :

    | colspan=18 | <small>'''[[Marine Tondelier]], …, retire sa candidature en
      faveur de [[Jean-Luc Mélenchon]], … ({{date|13|12|2026}})<ref>…

Un retrait enlève toutes les listes contenant ce candidat de la prévision et des
courbes du site (`model/core/champs.py`). D'où une lecture étroite : le SUJET est
le premier lien de la ligne, le verbe doit suivre hors de toute référence, la
ligne doit être datée. Une déclaration de candidature postérieure annule le
retrait. Tout changement par rapport à la veille est signalé (issue), la page
étant modifiable par n'importe qui.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from sondages.wiki import _MONTHS, _strip_accents

COLONNES = ["candidat", "date", "nom_complet"]

_REF = re.compile(r"<ref[^>]*/>|<ref.*?</ref>", re.I | re.S)
_LIEN = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]*)?\]\]")
_RETRAIT = re.compile(
    r"\b(?:retire|a retire|annonce retirer|annonce le retrait de) sa candidature"
    r"|\brenonce a (?:sa candidature|se presenter|etre candidat|briguer)"
    r"|\babandonne sa candidature|\bse desiste\b|\bmet fin a sa (?:candidature|campagne)", re.I)
_DECLARATION = re.compile(
    r"\b(?:officialise|annonce|declare|maintient) sa candidature|\bse declare candidate?\b"
    r"|\best designee? candidate?\b", re.I)
_DATE_MODELE = re.compile(r"\{\{\s*date[^|{}]*\|\s*(\d{1,2})\s*\|\s*([^|{}]+?)\s*\|\s*(\d{4})", re.I)
_DATE_TEXTE = re.compile(r"\((\d{1,2})(?:er)? ([a-zéûA-Z]+) (\d{4})\)")


def _date(txt: str) -> pd.Timestamp | None:
    m = _DATE_MODELE.search(txt) or _DATE_TEXTE.search(txt)
    if not m:
        return None
    jour, mois, an = m.groups()
    mois = int(mois) if mois.isdigit() else _MONTHS.get(_strip_accents(mois).lower())
    try:
        return pd.Timestamp(year=int(an), month=int(mois), day=int(jour))
    except (TypeError, ValueError):
        return None


def evenements(wikitext: str) -> list[tuple[str, pd.Timestamp, str]]:
    """[(nom complet, date, "retrait" | "declaration")] des lignes d'événements."""
    out = []
    for ligne in _REF.sub("", wikitext).split("\n"):
        if not ligne.startswith("|") or "colspan" not in ligne:
            continue
        lien, jour = _LIEN.search(ligne), _date(ligne)
        if not lien or jour is None:
            continue
        # Le verbe APRÈS le sujet : « X retire sa candidature en faveur de Y ».
        suite = _strip_accents(ligne[lien.end():]).replace("’", "'")
        nature = ("retrait" if _RETRAIT.search(suite)
                  else "declaration" if _DECLARATION.search(suite) else None)
        if nature:
            out.append((lien.group(1).strip(), jour, nature))
    return out


def _cle(nom: str) -> list[str]:
    return _strip_accents(nom).lower().replace("-", " ").split()


def extrait_retraits(wikitext: str, candidats) -> pd.DataFrame:
    """Une ligne par candidat retiré. `candidats` : noms tels que publiés dans les
    sondages (« Tondelier ») ; le nom complet s'y rattache par SUFFIXE."""
    dernier: dict[str, tuple] = {}
    for nom, jour, nature in evenements(wikitext):
        c = [x for x in candidats if _cle(nom)[-len(_cle(x)):] == _cle(x)]
        if len(c) != 1:          # jamais sondé, ou homonymie : on n'invente pas
            continue
        if c[0] not in dernier or jour >= dernier[c[0]][0]:
            dernier[c[0]] = (jour, nature, nom)
    lignes = [{"candidat": c, "date": str(j.date()), "nom_complet": n}
              for c, (j, nature, n) in sorted(dernier.items()) if nature == "retrait"]
    return pd.DataFrame(lignes, columns=COLONNES)


def maj_retraits(wikitext: str, candidats, out: Path) -> pd.DataFrame:
    """Écrit le fichier des retraits et signale tout changement.

    Page sans AUCUN retrait lisible alors qu'on en connaissait : mise en page
    changée plutôt que retour groupé en campagne, on garde l'existant."""
    from pipeline.alertes import signale
    neuf = extrait_retraits(wikitext, candidats)
    ancien = pd.read_csv(out, dtype=str) if out.exists() else pd.DataFrame(columns=COLONNES)
    if neuf.empty and not ancien.empty:
        signale("retraits", "retraits de candidature illisibles",
                "Plus aucun retrait lu sur la page Wikipédia : la liste précédente est "
                "conservée (" + ", ".join(ancien["candidat"]) + ").", niveau="warning")
        return ancien
    a = dict(zip(ancien["candidat"], ancien["date"]))
    n = dict(zip(neuf["candidat"], neuf["date"]))
    if a != n and out.exists():
        lignes = ([f"- {c} : retrait le {n[c]}" for c in n if a.get(c) != n[c]]
                  + [f"- {c} : n'est plus marqué comme retiré" for c in a if c not in n])
        signale("retraits", "retraits de candidature modifiés",
                "Lu sur la page Wikipédia, déjà pris en compte par le site (les listes "
                "contenant un candidat retiré ne servent plus) :\n\n" + "\n".join(lignes)
                + "\n\nSi c'est une erreur ou un vandalisme, corriger la page Wikipédia.",
                niveau="warning")
    neuf.to_csv(out, index=False)
    return neuf
