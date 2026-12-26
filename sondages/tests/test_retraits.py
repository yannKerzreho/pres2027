"""Retraits officiels lus sur la page Wikipédia (lignes d'événements)."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sondages.retraits import extrait_retraits, maj_retraits

TONDELIER = ("| colspan=18 bgcolor=\"#cecece\" | <small>'''[[Marine Tondelier]], secrétaire "
             "nationale des [[Les Écologistes|Écologistes]] (LE), retire sa candidature en faveur "
             "de [[Jean-Luc Mélenchon]] ({{date|13|12|2026}})<ref>{{Lien web|date=2026-12-14}}</ref>")
POUTOU = ("| colspan=\"18\" | <small>''' [[Philippe Poutou]] renonce à briguer une quatrième "
          "candidature (10 avril 2025)<ref name=\"x\" />")
RIVAL = ("| colspan=17 | [[Éric Zemmour]] officialise sa candidature ({{date|17|09|2026}})"
         "<ref>{{Lien web|titre=Marine Le Pen retire sa candidature}}</ref>")
NOMS = ["Tondelier", "Mélenchon", "Poutou", "Zemmour", "Le Pen"]


def test_le_sujet_est_retire_pas_le_beneficiaire():
    d = extrait_retraits("\n".join([TONDELIER, POUTOU, RIVAL]), NOMS)
    assert dict(zip(d["candidat"], d["date"])) == {"Tondelier": "2026-12-13", "Poutou": "2025-04-10"}


def test_retour_en_campagne_annule_le_retrait():
    retour = "| colspan=18 | [[Marine Tondelier]] annonce sa candidature ({{date|20|12|2026}})"
    assert extrait_retraits(retour + "\n" + TONDELIER, NOMS).empty


def test_ligne_non_datee_ou_hors_tableau_ignoree():
    sans_date = TONDELIER.replace("({{date|13|12|2026}})", "")
    prose = "[[Marine Tondelier]] retire sa candidature ({{date|13|12|2026}})"
    assert extrait_retraits(sans_date + "\n" + prose, NOMS).empty


def test_changement_signale_et_page_illisible_conservee(tmp_path, monkeypatch):
    import pipeline.alertes
    vus = []
    monkeypatch.setattr(pipeline.alertes, "signale", lambda cle, titre, *a, **k: vus.append(titre))
    f = tmp_path / "r.csv"
    maj_retraits(POUTOU, NOMS, f)
    assert not vus                                          # première écriture
    maj_retraits(POUTOU + "\n" + TONDELIER, NOMS, f)
    assert vus == ["retraits de candidature modifiés"]
    maj_retraits("page vide", NOMS, f)                      # mise en page changée
    assert set(pd.read_csv(f)["candidat"]) == {"Poutou", "Tondelier"}
