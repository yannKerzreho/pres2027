"""Tests de `model/listes.py` : courbes gp-pooling par liste de candidats.

La règle (validée par l'utilisateur) choisit QUELLES listes afficher d'après les
derniers sondages ; l'ajustement, lui, porte sur TOUT l'historique de la liste.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model.core.live_dataset import load_raw_polls
from model.core.champs import PART_PRESENCE, champ_du_jour, presence
from model.listes import (
    GPListe, champs, classement, cle_champ, historique, id_champ, libelle_liste, produire,
)
from model.models.gp_pooling.model import GPPooling

A = ["Le Pen", "Mélenchon", "Philippe"]
B = ["Le Pen", "Mélenchon", "Attal"]
C = ["Bardella", "Mélenchon", "Philippe"]


def _raw(sondages):
    """`sondages` : [(notice, date, [champ, champ…])] — une hypothèse par champ."""
    rows = []
    for notice, d, chs in sondages:
        for k, ch in enumerate(chs):
            for nom in ch:
                rows.append({"scenario_id": f"{notice}-{k}", "notice": notice,
                             "date_fin": pd.Timestamp(d), "candidat": nom,
                             "intention": 100 / len(ch)})
    return pd.DataFrame(rows)


def test_cle_insensible_a_l_ordre_aux_accents_et_aux_tirets():
    assert cle_champ(["Mélenchon", "Le Pen"]) == cle_champ(["le pen", "Melenchon"])
    assert cle_champ(["Dupont-Aignan"]) == cle_champ(["Dupont Aignan"])
    assert id_champ(cle_champ(A)) == id_champ(cle_champ(list(reversed(A))))


def test_un_candidat_de_plus_fait_un_autre_champ():
    # Aucune équivalence entre champs : c'est la définition de gp-pooling.
    assert cle_champ(A) != cle_champ(A + ["Arthaud"])


def test_classement_compte_les_sondages_recents_pas_les_hypotheses():
    # s1 teste A deux fois (deux hypothèses) : compte pour UN sondage.
    raw = _raw([("s1", "2026-10-01", [A, A]), ("s2", "2026-10-02", [B]),
                ("s3", "2026-10-03", [B]), ("s4", "2026-10-04", [A, B])])
    top = classement(champs(raw), "2026-10-10", min_total=1, min_recents=1)
    assert [x["cle"] for x in top] == [cle_champ(B), cle_champ(A)]
    assert [x["n_recents"] for x in top] == [3, 2]


def test_classement_ne_regarde_que_les_n_derniers_sondages():
    vieux = [(f"v{i}", f"2026-03-{i + 1:02d}", [C]) for i in range(8)]
    recents = [(f"r{i}", f"2026-10-{i + 1:02d}", [A]) for i in range(3)]
    ch = champs(_raw(vieux + recents))
    top = classement(ch, "2026-10-31", n_recents=3, min_recents=1, min_total=1)
    assert [x["cle"] for x in top] == [cle_champ(A)]
    # …mais n_total compte bien tout l'historique
    top = classement(ch, "2026-10-31", n_recents=11, min_recents=1, min_total=1)
    assert {x["cle"]: x["n_total"] for x in top} == {cle_champ(C): 8, cle_champ(A): 3}


def test_classement_plafond_et_planchers():
    raw = _raw([(f"s{i}", f"2026-10-{i + 1:02d}", [A, B, C, A + ["Zemmour"]])
                for i in range(4)] + [("s9", "2026-10-20", [["Seul"]])])
    top = classement(champs(raw), "2026-10-31", n_max=3, min_recents=2, min_total=3)
    assert len(top) == 3
    assert cle_champ(["Seul"]) not in {x["cle"] for x in top}   # 1 seul sondage


def test_classement_respecte_as_of():
    raw = _raw([("s1", "2026-10-01", [A]), ("s2", "2026-10-02", [A]),
                ("s3", "2026-11-01", [B]), ("s4", "2026-11-02", [B])])
    top = classement(champs(raw), "2026-10-15", min_total=1)
    assert [x["cle"] for x in top] == [cle_champ(A)]


def test_historique_note_entrees_et_sorties():
    sondages = [(f"a{i}", f"2026-01-{i + 1:02d}", [A]) for i in range(3)] + \
               [(f"b{i}", f"2026-02-{i + 1:02d}", [B]) for i in range(12)]
    evts, depuis = historique(champs(_raw(sondages)), "2026-03-01", depuis="2026-01-01")
    entrees = [(e["date"], e["id"]) for e in evts if e["type"] == "entree"]
    sorties = [(e["date"], e["id"]) for e in evts if e["type"] == "sortie"]
    assert ("2026-01-01", id_champ(cle_champ(A))) in entrees     # prévision : sans plancher
    assert any(i == id_champ(cle_champ(A)) for _, i in sorties)   # poussée hors des 10 derniers
    assert depuis == {cle_champ(B): "2026-02-03"}


def test_libelle_dit_la_difference_avec_la_prevision():
    assert libelle_liste(A, A) == "liste de la prévision"
    assert libelle_liste(B, A) == "avec Attal, sans Philippe"
    assert libelle_liste(A + ["Attal"], A) == "avec Attal"


def _retraits(**k):
    return {n.lower(): pd.Timestamp(d) for n, d in k.items()}


def test_retrait_ecarte_les_listes_des_le_jour_de_l_annonce():
    raw = _raw([(f"s{i}", f"2026-10-0{i + 1}", [B]) for i in range(4)]
               + [("t1", "2026-10-05", [A]), ("t2", "2026-10-06", [A])])
    r = _retraits(Attal="2026-10-10")
    assert champ_du_jour(raw, "2026-10-09", r)["cle"] == cle_champ(B)
    # aucun sondage nouveau : c'est la date du retrait qui fait basculer ; A n'a
    # que 2 sondages, sous le plancher, mais une liste périmée serait pire.
    assert champ_du_jour(raw, "2026-10-10", r)["cle"] == cle_champ(A)
    assert cle_champ(B) not in {x["cle"] for x in classement(champs(raw), "2026-10-10", retraits=r)}


def test_historique_note_la_sortie_au_jour_du_retrait():
    raw = _raw([(f"s{i}", f"2026-10-0{i + 1}", [B]) for i in range(4)])
    evts, _ = historique(champs(raw), "2026-10-31", retraits=_retraits(Attal="2026-10-10"))
    assert ("2026-10-10", "sortie") in {(e["date"], e["type"]) for e in evts}


def test_prevision_sans_liste_ecrite_a_la_main():
    """gp-pooling suit la liste des sondages, quels que soient les candidats."""
    X = ["Inconnu", "Nouveau", "Le Pen"]
    raw = _raw([(f"s{i}", f"2026-10-0{i + 1}", [X]) for i in range(3)] + [("t", "2026-10-09", [A])])
    raw["slot"] = raw["candidat"]
    used = GPPooling().used_polls(raw, "2026-10-31")
    assert set(used["slot"]) == set(X) and used["notice"].nunique() == 3


def test_un_candidat_teste_partout_est_dans_la_prevision():
    """2026-12-26 : Lisnard, dans 10 sondages sur 10, était absent de la prévision
    parce que les grandes listes s'éparpillent en variantes."""
    grand = A + ["Lisnard", "Retailleau"]
    raw = _raw([("s1", "2026-10-01", [grand + ["Riner"], A]), ("s2", "2026-10-02", [grand + ["Polony"], A]),
                ("s3", "2026-10-03", [grand, A]), ("s4", "2026-10-04", [grand + ["Villepin"], A])])
    assert classement(champs(raw), "2026-10-31", retraits={})[0]["cle"] == cle_champ(A)
    choisi = champ_du_jour(raw, "2026-10-31", {})["candidats"]
    assert {"Lisnard", "Retailleau"} <= set(choisi)


def test_prevision_reelle_contient_tous_les_candidats_en_course():
    raw = load_raw_polls(as_of="2026-12-17")
    n, total = presence(champs(raw), "2026-12-17")
    choisi = set(champ_du_jour(raw, "2026-12-17")["cle"].split("|"))
    assert {c for c, k in n.items() if k >= PART_PRESENCE * total} <= choisi
    assert "lisnard" in choisi and "tondelier" not in n


def test_tondelier_absente_de_la_prevision_apres_son_retrait():
    raw = load_raw_polls(as_of="2026-12-17")
    assert "Tondelier" not in champ_du_jour(raw, "2026-12-17")["candidats"]


@pytest.fixture(scope="module")
def raw_reel():
    return load_raw_polls(as_of="2026-11-13")


def test_l_ajustement_utilise_tout_l_historique_de_la_liste(raw_reel):
    ch = champs(raw_reel)
    top = classement(ch, "2026-11-13")
    assert top, "aucune liste retenue sur les données réelles"
    for e in top:
        mdl = GPListe(e["cle"], e["candidats"])
        used = mdl.used_polls(raw_reel)
        assert used["notice"].nunique() == e["n_total"]           # pas seulement les récents
        assert set(used["slot"]) == set(e["candidats"])           # champ complet, rien de perdu


def test_liste_de_reference_est_le_champ_de_gp_pooling(raw_reel):
    ref = GPPooling().used_polls(raw_reel)
    assert champs(ref)["cle"].nunique() == 1


def test_produire_ecrit_le_manifeste_et_nettoie(raw_reel, tmp_path):
    (tmp_path / "perimee.json").write_text("{}")
    m = produire(raw_reel, "2026-11-13", dossier=tmp_path)
    assert not (tmp_path / "perimee.json").exists()
    assert 1 <= len(m["listes"]) <= 3
    assert m["listes"][0]["reference"]             # la prévision en tête
    for x in m["listes"]:
        if x["reference"]:
            assert x["fichier"] is None            # le front réutilise le snapshot gp-pooling
            continue
        c = json.loads((tmp_path / Path(x["fichier"]).name).read_text())
        assert c["n_sondages"] == x["n_total"]
        assert set(c["trajectoire"]["slots"]) == set(c["candidats"])
        moy = sum(c["nowcast"][s]["mean"] for s in c["candidats"])
        assert moy == pytest.approx(1.0, abs=0.01)
    assert {e["type"] for e in m["evenements"]} <= {"entree", "sortie"}


def test_run_produit_les_listes_et_isole_leur_echec(monkeypatch):
    """Le passage complet appelle `produire` ; s'il échoue, les modèles ont
    quand même écrit leurs snapshots et le job sort en erreur (rouge, visible)."""
    import model.listes
    import model.run as run

    vus = []
    monkeypatch.setattr(run, "_produit", lambda mid, *a: vus.append(mid))
    monkeypatch.setattr(run, "load_raw_polls", lambda as_of=None: pd.DataFrame({"x": [1]}))

    def casse(raw, as_of):
        raise RuntimeError("boum")
    monkeypatch.setattr(model.listes, "produire", casse)
    import model.derniers_sondages
    monkeypatch.setattr(model.derniers_sondages, "produire", lambda raw, as_of: None)
    with pytest.raises(SystemExit, match="listes"):
        run.run("all", as_of="2026-11-13")
    assert vus                                   # les modèles sont passés avant

    vus.clear()
    monkeypatch.setattr(model.listes, "produire",
                        lambda raw, as_of: vus.append("listes") or {"listes": []})
    run.run("gp-pooling", as_of="2026-11-13")    # un --model isolé : pas de listes
    assert "listes" not in vus
