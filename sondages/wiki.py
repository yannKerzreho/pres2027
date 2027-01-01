"""Ingestion depuis les pages Wikipedia « Liste de sondages sur l'élection
présidentielle française » — source **primaire** pour 2027 (remplace le
pipeline PDF `ingest.py`/`parse_pdf.py` en ingestion courante).

Pourquoi : les contributeurs de la page font déjà, notice par notice, le
travail de lecture et de normalisation dans un tableau wikitext unique et
homogène — pour TOUS les instituts, pas seulement les 4 outillés par
`parse_pdf.py`. Chaque cellule « Sondeur » lie directement vers le PDF de la
notice Commission des sondages (`notice_url`), donc la traçabilité du contrat
`schema.py` est préservée. Les hypothèses multiples d'une même notice sont
conservées comme des sous-lignes `rowspan` distinctes (pas une seule
hypothèse par sondage).

Robustesse — trois pièges vérifiés en pratique sur du wikitext réel :
  1. Les colonnes candidats bougent au fil de la campagne -> mapping PAR NOM
     d'en-tête (`_header_names`), jamais par position.
  2. Les valeurs dans un template de style (`{{blanc|14}}`, `{{formatnum:1415}}`)
     disparaissent silencieusement si on ne les désamorce pas explicitement
     (`strip_code()` jette les templates par défaut). Liste blanche stricte ;
     tout template RESTANT après désamorçage est un signal d'alerte loggé
     (`unsupported_template`), pas une valeur ignorée en silence.
  3. Une cellule fusionnée (`colspan`) répétée sur ses colonnes couvertes
     double/triple-compte si on ne déduplique pas par identité d'objet.

Généralisé et validé sur les pages 2027/2022/2017 (pas seulement 2027) : le
nombre de colonnes méta avant les candidats varie (2017 intercale
« Abstention, blanc ou nul »), le tour 1er/2e n'a pas le même numéro de
section d'une page à l'autre, une section peut empiler plusieurs tableaux
sous un même titre (« hypothèses abandonnées », un par
`{{Boîte déroulante/début|titre=...}}`), des lignes « (rolling) » republient
une moyenne glissante dans le même tableau qu'un sondage brut, et un institut
non reconnu est le signal le plus fiable d'une ligne de RAPPEL (résultat
officiel inséré en comparaison) plutôt qu'un vrai sondage — toujours écarté,
jamais deviné. Comparé au pipeline PDF/NSPPolls sur 2022 (Ifop, hypothèse de
base) : 91/108 valeurs identiques à ±0,6 pt, le reste à ≤1,5 pt (arrondi).

Garde-fou : somme ~100 % par (notice, hypothèse, tour), tolérance resserrée
par rapport au pipeline PDF ([90,110]) — sur du wikitext propre, un écart
franc signale presque toujours un bug de parsing plutôt qu'un vrai sondage
aberrant. PAS de tolérance nulle : l'arrondi à 0,5 point des pourcentages
publiés fait régulièrement dévier la somme réelle d'un point (vérifié sur les
fixtures PDF existantes : Ipsos/Odoxa y somment à 99,0 — jamais 100,0 pile).

Le pipeline PDF reste utile en **spot-check** (cf. `README.md`) : on n'a plus
besoin qu'il couvre tous les instituts pour la production, donc plus besoin
non plus du fallback LLM (`extract_llm.py`) en ingestion primaire.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import unicodedata
from itertools import groupby, product
from pathlib import Path

import mwparserfromhell as mwph
import pandas as pd
import pdfplumber
import requests

from sondages import schema
from sondages.parse_pdf import detect_institut, _iso as _pdf_iso

PDF_CACHE = Path(__file__).resolve().parent.parent / "data" / "raw" / "pdf_wiki"

API_URL = "https://fr.wikipedia.org/w/api.php"
USER_AGENT = "pres2027-sondages/0.1 (+https://github.com/yannKerzreho/pres2027)"
DEFAULT_PAGE = "Liste de sondages sur l'élection présidentielle française de 2027"
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "data" / "parsed" / "intentions_2027_wiki.csv"

# Tolérance de somme par (notice, hypothèse, tour) — cf. docstring module.
SUM_LO, SUM_HI = 97.0, 103.0

# Templates dont on connaît le rôle. VALUE = porte une donnée qu'on réinjecte
# en clair ; STYLE = pure mise en forme, supprimé sans perte d'information.
def _unwrap_date_template(m: "re.Match") -> str:
    # {{date|15 avril 2017}} (1 paramètre) OU {{date|07|07|2026}} (jour|mois|année
    # séparés) -> on rejoint les paramètres par un espace dans les deux cas.
    return m.group(1).replace("|", " ")


_VALUE_TEMPLATES = [
    (re.compile(r"\{\{\s*blanc\s*\|([^{}]*)\}\}", re.I), r"\1"),
    # `{{formatnum:1415}}` ET `{{Formatnum|964}}` : la forme à pipe était jetée,
    # échantillon vide sur 4 sondages (dont 3 des 4 plus récents, nov. 2026).
    (re.compile(r"\{\{\s*formatnum\s*[:|]([^{}]*)\}\}", re.I), r"\1"),
    (re.compile(r"\{\{\s*date-?\s*\|([^{}]*)\}\}", re.I), _unwrap_date_template),  # {{date-|…}} : 2002-2012
    # « 31 août - {{1er}} septembre » (Cluster17, sept. 2026) : sans ça le
    # template était jeté par `strip_code`, la date devenait « 31 août -
    # septembre » et `_parse_dates` retombait sur le seul 31 août.
    (re.compile(r"\{\{\s*1er\s*\}\}", re.I), "1"),
    (re.compile(r"\{\{\s*(?:er|e|ère|re)\s*\}\}", re.I), ""),  # exposants (1{{er}})
    # « {{nobr|30 avr. - 1{{er}} mai}} » (2017) : APRÈS les exposants imbriqués
    (re.compile(r"\{\{\s*(?:nobr|nowrap)\s*\|([^{}]*)\}\}", re.I), r"\1"),
]
_STYLE_TEMPLATES = [
    re.compile(r"\{\{\s*Infobox Parti politique fran[çc]ais/couleurs\s*\|[^{}]*\}\}", re.I),
    re.compile(r"\{\{\s*Sondeur\s*\|[^{}]*\}\}", re.I),
    re.compile(r"\{\{\s*unité?/?2?\s*\|[^{}]*\}\}", re.I),
]

_MONTHS = {m: i for i, m in enumerate(
    ["janvier", "février", "mars", "avril", "mai", "juin", "juillet",
     "août", "septembre", "octobre", "novembre", "décembre"], start=1)}
_MONTHS.update({"fevrier": 2, "aout": 8, "decembre": 12})  # variantes sans accent
_MONTHS.update({  # abréviations courantes ("avr.", "janv.")
    "janv": 1, "fevr": 2, "févr": 2, "avr": 4, "juil": 7,
    "sept": 9, "oct": 10, "nov": 11, "dec": 12, "déc": 12,
    "fév": 2, "fev": 2,  # « 27 fév. - 3 mars » (2017)
})


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s)
                   if unicodedata.category(c) != "Mn")


# --- Client API Wikipedia -----------------------------------------------------
def _api_get(params: dict) -> dict:
    r = requests.get(API_URL, params={**params, "format": "json"},
                     headers={"User-Agent": USER_AGENT}, timeout=30)
    r.raise_for_status()
    return r.json()


def fetch_sections(page: str = DEFAULT_PAGE) -> list[dict]:
    return _api_get({"action": "parse", "page": page, "prop": "sections"})["parse"]["sections"]


def fetch_page_wikitext(page: str = DEFAULT_PAGE) -> str:
    return _api_get({"action": "parse", "page": page, "prop": "wikitext"})["parse"]["wikitext"]["*"]


def fetch_section_wikitext(page: str, section_index: str) -> str:
    return _api_get({"action": "parse", "page": page, "prop": "wikitext",
                     "section": section_index})["parse"]["wikitext"]["*"]


# Sections qui NE sont PAS des tableaux de sondages bruts (même sous une
# rubrique 1er/2e tour) : moyennes glissantes, matrices de reports de voix,
# estimations post-scrutin, sous-échantillons non représentatifs (mêmes
# catégories que `parse_pdf._is_biased_subsample` côté PDF). Les inclure
# corromprait le dataset avec des données dérivées faussement étiquetées
# « sondage brut ».
# Même logique au niveau d'une Boîte déroulante (sous-tableau d'une section) :
# « Sondages comptant le vote blanc comme un vote exprimé » (section « Autres »
# de la page 2027) republie des sondages du tableau principal avec « Vote blanc »
# en option de réponse — autre dénominateur que le contrat (% des exprimés), et
# même PDF que la ligne principale : le `scenario_id` (institut × date ×
# hypothèse) des deux lignes coïncidait, et le site voyait une hypothèse à 200 %.
_EXCLUDE_BOITE = re.compile(r"vote\s+blanc.*exprim", re.I)

_EXCLUDE_SECTION = re.compile(
    r"rolling|synth[eè]se graphique|estimation|report.*voix|sous.?[ée]chantillon|"
    r"probabilit|sous-?électorat", re.I)


def leaf_sections(sections: list[dict]) -> list[tuple[dict, str]]:
    """Sections « feuille » (contiennent potentiellement des tableaux) sous les
    rubriques 1er/2e tour, avec le tour associé. On prend les feuilles (pas les
    parents) pour éviter de re-télécharger deux fois le même contenu.

    Le tour est déterminé par le TITRE de la rubrique de plus haut niveau
    (pas par un numéro fixe) : l'ordre 1er/2e tour n'est pas le même d'une
    page à l'autre (2017 a le 2e tour AVANT le 1er tour dans le sommaire)."""
    numbers = {s["number"] for s in sections}
    tour_by_top_number: dict[str, str] = {}
    for s in sections:
        if s["toclevel"] != 1:
            continue
        low = _strip_accents(s["line"]).lower()
        if "premier tour" in low:
            tour_by_top_number[s["number"]] = "Premier tour"
        elif "second tour" in low or "deuxieme tour" in low:
            tour_by_top_number[s["number"]] = "Deuxième tour"

    out = []
    for s in sections:
        num = s["number"]
        top = num.split(".")[0]
        if top not in tour_by_top_number:
            continue
        if _EXCLUDE_SECTION.search(_strip_accents(s["line"])):
            continue
        if any(other != num and other.startswith(num + ".") for other in numbers):
            continue  # a des enfants -> pas une feuille, sera couverte par eux
        out.append((s, tour_by_top_number[top]))
    return out


# --- Parsing bas niveau d'une wikitable (grille avec rowspan/colspan) --------
def _top_level_split(s: str):
    """Coupe au premier '|' de profondeur 0 (hors {{...}}, [[...]], [http...]).
    Renvoie (attrs, contenu) ou (None, s) si aucune profondeur 0 trouvée."""
    depth, i = 0, 0
    while i < len(s):
        two = s[i:i + 2]
        if two in ("{{", "[["):
            depth += 1; i += 2; continue
        if two in ("}}", "]]"):
            depth -= 1; i += 2; continue
        if s[i] == "[":
            depth += 1; i += 1; continue
        if s[i] == "]":
            depth -= 1; i += 1; continue
        if s[i] == "|" and depth == 0:
            return s[:i], s[i + 1:]
        i += 1
    return None, s


_FILE_NS = re.compile(r"\s*:?\s*(fichier|file|image)\s*:", re.I)


_TAG = re.compile(r"</?[a-z][^<>]*>", re.I)


def _desamorce(raw: str) -> tuple[str, str | None, list[str], set[str]]:
    """Désamorce les templates connus ; renvoie (texte, URL externe, noms des
    wikiliens internes DANS L'ORDRE, noms des templates INCONNUS restants).
    Un template inconnu est un signal d'alerte : il pourrait porter une
    valeur qu'on jetterait silencieusement sinon.

    Les wikiliens internes servent à identifier le(s) candidat(s) NOMMÉ(S)
    DANS LA CELLULE plutôt que dans l'en-tête : la colonne RN a un en-tête
    générique « Candidat RN » tant que le candidat n'est pas arrêté, mais
    chaque cellule lie vers le candidat effectivement testé pour cette
    hypothèse (ex. `[[Jordan Bardella|Bardella]]`) — sans ça, tous les
    sondages Bardella/Le Pen se retrouvent étiquetés "CandidatRN" et
    disparaissent du mapping candidat en aval.

    PLUSIEURS liens dans la même cellule séparés par « / » (ex.
    `[[Bardella]] / [[Le Pen]]`, observé réellement sur OpinionWay 10-11 juin
    2026 : Wikipedia indique explicitement que le MÊME score vaut pour les
    deux candidats, quand le sondeur ne distingue pas les deux hypothèses
    pour cette question) sont TOUS retournés — `extract_notices` décide quoi
    en faire (garder que le premier casse silencieusement le second, cf. bug
    corrigé le 2026-08-10 : les 3 hypothèses de ce sondage ressortaient 100%
    Bardella, jamais Le Pen). Un cas à NE PAS confondre : un lien vers le
    PARTI entre parenthèses (« [[Hollande]] ([[Parti socialiste|PS]]) ») a
    aussi 2 liens mais n'est PAS une alternative de candidat — d'où le test
    sur « / » explicite dans le texte, pas juste `len(links) > 1`."""
    for pat, repl in _VALUE_TEMPLATES:
        raw = pat.sub(repl, raw)
    for pat in _STYLE_TEMPLATES:
        raw = pat.sub("", raw)
    raw = re.sub(r"<br\s*/?>", " ", raw, flags=re.I)  # « [[Jack Lang|Jack<br>Lang]] » -> « JackLang » sinon
    code = mwph.parse(raw)
    unknown = {str(t.name).strip() for t in code.filter_templates()}
    for ref in code.filter_tags(matches=lambda t: t.tag == "ref"):
        try:
            code.remove(ref)
        except ValueError:
            pass
    # Photos d'en-tête `[[Fichier:...|alt=...|50x50px]]` (ajoutées sur la page
    # 2027 le 2026-11-17) : un lien de fichier n'est jamais un candidat. Laissé
    # en place, il passait pour le PREMIER wikilien de la cellule -> nom de
    # candidat « alt=Nathalie Arthaud|50x50px » ou « 50x50px », tous les
    # sondages 2026 du 1er tour rejetés par le garde-fou de somme.
    for fl in code.filter_wikilinks(matches=lambda l: _FILE_NS.match(str(l.title))):
        try:
            code.remove(fl)
        except ValueError:
            pass
    ext = code.filter_external_links()
    url = str(ext[0].url) if ext else None
    links = code.filter_wikilinks()
    # `strip_code` laisse tel quel un tag JAMAIS REFERMÉ : l'en-tête 2026-12-25
    # « Tondelier<br><small>(LE)<br><small></small> » donnait un candidat
    # « Tondelier <small> » distinct de Tondelier (56 lignes, spatial-pooling
    # bloqué). Seuls les tags sont visés : « <0,5 » n'est pas touché.
    text = _TAG.sub(" ", code.strip_code())
    text = re.sub(r"\s+", " ", text).strip()
    if len(links) > 1 and "/" in text:
        linked_names = [_link_name(l) for l in links]
    else:
        linked_names = [_link_name(links[0])] if links else []
    return text, url, linked_names, unknown


def _link_name(link) -> str:
    """Texte affiché d'un wikilien, SANS balisage : `[[Xavier Bertrand|<small>
    Bertrand</small>]]` donnait le candidat « <small>Bertrand</small> », un nom
    distinct de « Bertrand » pour tout consommateur (observé : « <small>Le
    Maire</small> », « '''<small>Bouamrane</small>''' » dans le CSV)."""
    raw = str(link.text or link.title)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]*>|'{2,}", "", mwph.parse(raw).strip_code())).strip()


# Une cellule « Autres » peut lister PLUSIEURS petits candidats, chacun
# « valeur<br>[[Nom]] », séparés par <hr> (13 cellules sur la page 2027 en
# nov. 2026). Lue d'un bloc, elle ne donnait que le PREMIER couple : le reste
# disparaissait, et l'hypothèse tombait sous SUM_LO (5 hypothèses rejetées)
# ou, pire, restait dans la tolérance avec des candidats manquants.
_HR = re.compile(r"<hr\s*/?>", re.I)


# Depuis le 2026-11-17, la cellule « Autres » de la page 2027 range ses petits
# candidats dans une boîte déroulante INLINE :
#   {{Boîte déroulante|titre=|contenu={{Nowrap|[[Natacha Polony|Polony]] 1,5}}<br/>{{Nowrap|[[Teddy Riner|Riner]] 4,5}} }}
# Un couple « nom valeur » par {{Nowrap}}, séparés par <br> (et non <hr>). Non
# dépliée, la cellule ne donnait qu'un candidat sur deux -> hypothèse sous
# SUM_LO, rejetée. Le <br> n'est un séparateur QU'À L'INTÉRIEUR de cette boîte :
# ailleurs il sépare la valeur du nom d'un même couple (« 3<br>[[Villepin]] »).
_BR = re.compile(r"<br\s*/?>", re.I)
_BOITE_INLINE_NAME = re.compile(r"^\s*bo[îi]te\s*d[ée]roulante\s*$", re.I)
_NOWRAP_NAME = re.compile(r"^\s*nowrap\s*$", re.I)


def _deplie_boite_inline(content: str) -> tuple[str, list[str]]:
    """Remplace chaque {{Boîte déroulante|contenu=...}} par son contenu (et
    {{Nowrap|x}} par x) ; renvoie (contenu déplié, segments à lire un par un —
    vide s'il n'y avait pas de boîte)."""
    code = mwph.parse(content)
    boites = [t for t in code.filter_templates(recursive=False)
              if _BOITE_INLINE_NAME.match(str(t.name)) and t.has("contenu")]
    if not boites:
        return content, []
    segments: list[str] = []
    for t in boites:
        inner = mwph.parse(str(t.get("contenu").value))
        for nw in inner.filter_templates(recursive=False):
            if _NOWRAP_NAME.match(str(nw.name)) and nw.has("1"):
                inner.replace(nw, str(nw.get("1").value))
        inner_s = str(inner).strip()
        segments.extend(s for s in _BR.split(inner_s) if s.strip())
        code.replace(t, inner_s)
    return str(code), segments


def _parse_cell(raw: str) -> dict:
    attrs_str, content = _top_level_split(raw)
    attrs = {}
    if attrs_str is not None and "=" in attrs_str:
        for m in re.finditer(r'(\w+)\s*=\s*"?([^"\s]+)"?', attrs_str):
            attrs[m.group(1)] = m.group(2)
    content, boite_segments = _deplie_boite_inline(content)
    text, url, linked_names, unknown = _desamorce(content)
    entries = []
    segments = boite_segments or _HR.split(content)
    if len(segments) > 1:
        for seg in segments:
            s_text, _, s_links, _ = _desamorce(seg)
            if s_text:
                entries.append({"text": s_text, "linked_names": s_links})
    return {"text": text, "url": url, "linked_names": linked_names, "unknown": unknown,
            "entries": entries,
            "rowspan": int(attrs.get("rowspan", 1)), "colspan": int(attrs.get("colspan", 1))}


def _split_row_cells(line_block: str) -> list[str]:
    cells, marker = [], None
    for line in line_block.split("\n"):
        line = line.rstrip()
        if line[:2] == "|+":
            # Légende du tableau, pas une cellule. Sans `|-` avant les en-têtes
            # (page 2027 depuis le 2027-01-01), elle fixait `marker` à « | » et
            # toute la ligne des candidats (« ! ») était jetée.
            continue
        if line[:1] in ("!", "|") and line[:2] not in ("|-", "|}"):
            marker = marker or line[0]
            if line[0] != marker:
                continue
            # en-tête : `!!` OU `||` (les deux valides, cf. « Reports de voix »)
            sep = r"!!|\|\|" if marker == "!" else r"\|\|"
            cells.extend(re.split(sep, line[1:]))
        elif cells and line and line[:1] not in ("|", "!") and line[:2] != "{|":
            # Ligne de CONTINUATION (sans marqueur de cellule) : en MediaWiki
            # elle appartient à la cellule en cours. Ignorée, elle tronquait
            # un modèle multi-lignes (`{{Boîte déroulante|contenu=` suivi des
            # candidats à la ligne, page 2027 depuis le 2026-11-17).
            cells[-1] += "\n" + line
    return cells


def _grid_from_table_text(table_text: str) -> list[list[dict]]:
    row_blocks = table_text.split("\n|-")
    grid: list[list[dict]] = []
    pending: dict[int, dict] = {}
    for rb in row_blocks:
        raw_cells = _split_row_cells(rb)
        if not raw_cells:
            continue
        parsed = [_parse_cell(c) for c in raw_cells]
        row_out, col, pi = [], 0, 0
        while pi < len(parsed) or any(v["remaining"] > 0 for v in pending.values()):
            if pending.get(col, {}).get("remaining", 0) > 0:
                row_out.append(pending[col]["cell"])
                pending[col]["remaining"] -= 1
                col += 1
                continue
            if pi >= len(parsed):
                break
            cell = parsed[pi]; pi += 1
            for k in range(cell["colspan"]):
                row_out.append(cell)
                if cell["rowspan"] > 1 and k == 0:
                    pending[col] = {"remaining": cell["rowspan"] - 1, "cell": cell}
                col += 1
        if row_out:
            grid.append(row_out)
    return grid


def parse_wikitables(section_wikitext: str) -> list[list[list[dict]]]:
    """Renvoie une liste de grilles (une par tableau `{| ... |}` trouvé)."""
    return [g for g, _ in parse_wikitables_with_titles(section_wikitext)]


# Certaines sections (ex. « hypothèses abandonnées ») empilent PLUSIEURS
# tableaux, chacun sous son propre {{Boîte déroulante/début|titre=...}} — le
# vrai libellé d'hypothèse est là, pas dans le titre de la section wiki qui
# les englobe tous. Sans ça, des candidats de duels DIFFÉRENTS partageant
# institut+date se retrouvent groupés sous la même hypothèse -> somme fausse.
_BOITE_TITRE = re.compile(r"\{\{\s*Bo[îi]te\s*d[ée]roulante\s*/\s*d[ée]but\s*\|\s*titre\s*=\s*([^\n|}]+)", re.I)


def parse_wikitables_with_titles(section_wikitext: str) -> list[tuple[list[list[dict]], str | None]]:
    """Renvoie [(grille, titre de la Boîte déroulante englobante ou None), ...]."""
    return [(g, t) for g, t, _ in parse_wikitables_avec_legende(section_wikitext)]


def parse_wikitables_avec_legende(section_wikitext: str
                                  ) -> list[tuple[list[list[dict]], str | None, tuple[str, int] | None]]:
    """Comme `parse_wikitables_with_titles`, + (année, mois) de la légende."""
    # Un tableau en commentaire (gabarit du mois à venir) n'est pas publié.
    section_wikitext = re.sub(r"<!--.*?-->", "", section_wikitext, flags=re.S)
    titres = [(m.start(), m.group(1).strip()) for m in _BOITE_TITRE.finditer(section_wikitext)]
    out = []
    for m in re.finditer(r"\{\|.*?\n\|\}", section_wikitext, re.S):
        grid = _grid_from_table_text(m.group(0))
        if not grid:
            continue
        titre = None
        for pos, t in titres:
            if pos < m.start():
                titre = t
            else:
                break
        out.append((grid, titre, legende_mois(m.group(0))))
    return out


# --- Reconstruction des enregistrements structurés ---------------------------
def _parse_dates(raw: str, year_hint: str | None = None,
                 month_hint: tuple[str, int] | None = None) -> tuple[str | None, str | None]:
    """« 22-24 juin 2026 », « 9 - 10 juillet 2026 », « 7-8 juillet » (année
    souvent ABSENTE du texte -> `year_hint`, tiré de l'URL de la notice qui
    contient toujours .../AAAA/mois/...), « 29 juin-2 juillet 2021 » (à cheval
    sur deux mois), « 30 décembre 2026 - 4 janvier 2027 », « 5 juin 2026 »."""
    raw = re.sub(r"\s+", " ", raw.strip())
    # à cheval sur deux mois : essayé EN PREMIER, sinon le motif "même mois"
    # ci-dessous matche juste le premier jour et ignore silencieusement la
    # fin de plage (et son année, si elle n'est là que sur le 2e mois).
    m = re.match(r"(\d{1,2})\s+([A-Za-zà-ÿ]+)\.?(?:\s+\d{4})?\s*(?:[-–]|au)\s*"
                r"(\d{1,2})\s+([A-Za-zà-ÿ]+)\.?(?:\s+(\d{4}))?", raw)
    if m:
        d1, mois1, d2, mois2, an = m.groups()
        an = an or year_hint
        m1, m2 = _MONTHS.get(mois1.lower()), _MONTHS.get(mois2.lower())
        if m1 and m2 and an:
            a1 = str(int(an) - 1) if m1 > m2 else an  # « 28 déc. - 3 janv. 2017 »
            return f"{a1}-{m1:02d}-{int(d1):02d}", f"{an}-{m2:02d}-{int(d2):02d}"
    # « 14 et 15 décembre 2015 » (pages 2017 : sondages 2013-2015)
    m = re.match(r"(\d{1,2})\s*(?:[-–]|au|et)\s*(\d{1,2})\s+([A-Za-zà-ÿ]+)\.?(?:\s+(\d{4}))?", raw)
    if m:
        d1, d2, mois, an = m.groups()
        an = an or year_hint
        mnum = _MONTHS.get(mois.lower())
        if mnum and an:
            return f"{an}-{mnum:02d}-{int(d1):02d}", f"{an}-{mnum:02d}-{int(d2):02d}"
    m = re.match(r"(\d{1,2})\s+([A-Za-zà-ÿ]+)\.?(?:\s+(\d{4}))?", raw)
    if m:
        d, mois, an = m.groups()
        an = an or year_hint
        mnum = _MONTHS.get(mois.lower())
        if mnum and an:
            iso = f"{an}-{mnum:02d}-{int(d):02d}"
            return iso, iso
    # « au 5 mars 2017 » : fin de terrain seule (début inconnu, jamais deviné).
    m = re.match(r"(?:du\s+)?au\s+(\d{1,2})\s+([A-Za-zà-ÿ]+)\.?(?:\s+(\d{4}))?$", raw)
    if m:
        d, mois, an = m.groups()
        an = an or year_hint
        mnum = _MONTHS.get(mois.lower())
        if mnum and an:
            return None, f"{an}-{mnum:02d}-{int(d):02d}"
    if month_hint:
        return _parse_jours(raw, *month_hint)
    return None, None


def _mois_precedent(an: str, mois: int) -> tuple[str, int]:
    return (an, mois - 1) if mois > 1 else (str(int(an) - 1), 12)


def _parse_jours(raw: str, an: str, mois: int) -> tuple[str | None, str | None]:
    """Cellule SANS mois (« du 15 au 17 », « le 20 », « du au 2 ») : le mois
    et l'année viennent de la légende du tableau (`|+ {{date|Mars 2017}}`,
    page 2017). La légende est le mois de FIN de terrain : « du 28 au 2 »
    commence le mois précédent."""
    m = re.match(r"(?:du\s+)?(\d{1,2})\s*(?:[-–]|au)\s*(\d{1,2})$", raw)
    if m:
        d1, d2 = int(m.group(1)), int(m.group(2))
        a1, m1 = _mois_precedent(an, mois) if d1 > d2 else (an, mois)
        return f"{a1}-{m1:02d}-{d1:02d}", f"{an}-{mois:02d}-{d2:02d}"
    m = re.match(r"(?:le\s+)?(\d{1,2})$", raw)
    if m:
        iso = f"{an}-{mois:02d}-{int(m.group(1)):02d}"
        return iso, iso
    m = re.match(r"(?:du\s+)?au\s+(\d{1,2})$", raw)  # « du au 2 » : début absent du wiki
    if m:
        return None, f"{an}-{mois:02d}-{int(m.group(1)):02d}"
    return None, None


_LEGENDE = re.compile(r"^\|\+(.*)$", re.M)


def legende_mois(table_text: str) -> tuple[str, int] | None:
    """(année, mois) si la légende du tableau est exactement « Mois AAAA »."""
    m = _LEGENDE.search(table_text)
    if not m:
        return None
    txt = _parse_cell(m.group(1))["text"].strip()
    m = re.fullmatch(r"([A-Za-zÀ-ÿ]+)\.?\s+(\d{4})", txt)
    if not m:
        return None
    mois = _MONTHS.get(m.group(1).lower())
    return (m.group(2), mois) if mois else None


_SUBST_NAME = re.compile(r"([A-ZÀ-Ÿ][A-Za-zÀ-ÿ'’\-]+(?:\s+[A-Za-zÀ-ÿ'’\-]+)*)\s*\(([A-ZÉ]{2,6})\)")
# En-tête placeholder ("Candidat RN", "Candidat LR"...) : le nom du sigle de
# parti n'est PAS un nom de candidat, ne devrait jamais apparaître comme tel.
_GENERIC_PLACEHOLDER = re.compile(r"^Candidat[A-ZÉ]", re.I)


def _header_names(names_row: list[dict]) -> list[str]:
    return [c["text"].split(" (")[0].split("(")[0].strip() for c in names_row]


# Sondeur/Date/Échantillon sont toujours les 3 premières colonnes, mais
# certaines pages (2017) intercalent une 4e colonne méta (« Abstention, blanc
# ou nul ») avant les candidats -> le nombre de colonnes méta n'est pas fixe,
# on le détecte par le LIBELLÉ plutôt qu'une position codée en dur.
def _is_meta_label(label: str) -> bool:
    label = _strip_accents(label).strip().lower()
    return (label in ("sondeur", "date", "dates") or "chantillon" in label
            or label.startswith("abstention"))


def extract_notices(grid: list[list[dict]], tour: str, hypothese_defaut: str | None,
                    warnings: list[str], year_hint: str | None = None,
                    month_hint: tuple[str, int] | None = None,
                    url_repli: str | None = None) -> list[dict]:
    # 1. repère la ligne d'en-tête "Sondeur"
    header_idx = next((i for i, row in enumerate(grid)
                       if _strip_accents(row[0]["text"]).strip().lower() == "sondeur"), None)
    if header_idx is None or header_idx + 1 >= len(grid):
        return []
    n_meta = 0
    for c in grid[header_idx]:
        if not _is_meta_label(c["text"]):
            break
        n_meta += 1
    # Sondeur/Date toujours présents ; Échantillon absent des pages 2002-2012
    # (la colonne candidat suivante était alors lue comme échantillon).
    has_ech = any("chantillon" in _strip_accents(c["text"]).lower() for c in grid[header_idx][:n_meta])
    n_meta = max(n_meta, 3 if has_ech else 2)
    names_row = grid[header_idx + 1]
    data_start = header_idx + 2
    # Mise en page 2027 depuis le 2026-11-17 : les noms (photo + lien) sont
    # dans la ligne « Sondeur » elle-même, la ligne suivante n'est que la
    # bande de couleurs des partis. On le reconnaît à une ligne suivante sans
    # aucun nom alors que la ligne d'en-tête en porte.
    if (not any(_header_names(names_row[n_meta:]))
            and any(_header_names(grid[header_idx][n_meta:]))):
        names_row = grid[header_idx]
        data_start = header_idx + 1
    candidates = _header_names(names_row[n_meta:])

    if data_start < len(grid):
        # ligne de couleurs (pure style) -> ignorée. Un test "toutes les
        # cellules vides" est fragile si une colonne d'en-tête (ex. "Autres")
        # a aussi rowspan=3 : son texte s'y propage. On tolère ces cellules
        # PROPAGÉES depuis l'en-tête (même objet), pas seulement les vides.
        header_cell_ids = {id(c) for c in grid[header_idx]} | {id(c) for c in names_row}
        row = grid[data_start]
        if all((not c["text"]) or id(c) in header_cell_ids for c in row[n_meta:]):
            data_start += 1
    data_rows = [r for r in grid[data_start:] if not (r and r[0] is r[-1])]  # bannières colspan=N

    records = []
    for _, group_iter in groupby(data_rows, key=lambda r: id(r[0])):
        group = list(group_iter)
        sondeur_cell, date_cell = group[0][0], group[0][1]
        ech_cell = group[0][2] if has_ech else {"text": "", "unknown": set()}
        if "rolling" in sondeur_cell["text"].lower():
            # moyenne glissante republiée dans le même tableau que les
            # sondages bruts (annotée « (rolling) ») -> pas une observation
            # indépendante, écartée pour ne pas fausser le calibrage.
            warnings.append(f"rolling écarté ({sondeur_cell['text']!r})")
            continue
        institut = detect_institut(sondeur_cell["text"])
        if institut is None:
            # pas un institut reconnu -> souvent une ligne de RAPPEL (résultat
            # officiel du tour précédent inséré en comparaison dans le tableau),
            # pas un sondage. On écarte plutôt que d'inventer un institut.
            warnings.append(f"institut non reconnu {sondeur_cell['text']!r} -> notice écartée")
            continue
        notice_url = sondeur_cell["url"] or url_repli
        # Repli année : URL de la notice (le plus précis, propre à CE sondage)
        # -> contexte de section/page (fourni par l'appelant). Le texte de
        # cellule wiki omet souvent l'année (donnée par le contexte).
        # La légende « Mois AAAA » du tableau (2017) passe AVANT l'URL : une
        # notice de décembre 2016 peut être publiée sous /2017/.
        # « /AAAA/mois/ » seulement : « bva.fr/…/sondage_fiche/1977/… » est un
        # identifiant de fiche, pas une année (BVA 5-7 avr. 2017 daté de 1977).
        m_year = re.search(r"/((?:19|20)\d{2})/(?:[01]?\d|[a-zéû]+)/", notice_url or "")
        notice_year_hint = (month_hint[0] if month_hint
                            else m_year.group(1) if m_year else year_hint)
        date_debut, date_fin = _parse_dates(date_cell["text"], notice_year_hint, month_hint)
        m_ech = re.search(r"\d+", ech_cell["text"].replace(" ", ""))
        echantillon = int(m_ech.group(0)) if m_ech else None
        notice_label = f"{institut} {date_cell['text']} (WP)"
        if notice_url == url_repli and date_fin and date_fin[:4] not in date_cell["text"]:
            # pas d'URL propre pour départager deux « Ifop 18 novembre » d'années
            # différentes (2002-2012) : l'année entre dans le libellé.
            notice_label = f"{institut} {date_cell['text']} {date_fin[:4]} (WP)"
        for meta_cell in (date_cell, ech_cell):
            if meta_cell["unknown"]:
                # Même logique que pour les cellules candidats : un template
                # inconnu dans la DATE a déjà coûté un jour de terrain ({{1er}}).
                warnings.append(f"template inconnu {meta_cell['unknown']} dans "
                                f"les métadonnées de {notice_label}")

        multi = len(group) > 1
        for gi, row in enumerate(group):
            hypothese = hypothese_defaut
            if tour == "Premier tour" and multi:
                hypothese = f"variante_{gi + 1}"
            elif tour == "Premier tour" and not multi:
                hypothese = None

            # Cellule à liens multiples (« [[Bardella]] / [[Le Pen]] » — même
            # score valable pour plusieurs candidats, cf. `_desamorce`) : la
            # 1ère alternative garde le libellé d'hypothèse d'origine
            # (comportement historique, rétro-compatible), chaque alternative
            # SUPPLÉMENTAIRE devient une hypothèse DISTINCTE avec le même
            # score — jamais fusionnées dans la même hypothèse, ça casserait
            # le garde-fou de somme ~100% (schema.py). Dédoublonné par
            # identité de cellule : une cellule à colspan>1 apparaît plusieurs
            # fois dans `row[n_meta:]`, une seule fois logiquement.
            seen_cell_ids, multi_name_cells = set(), []
            for ci, (_, cell) in enumerate(zip(candidates, row[n_meta:])):
                if len(cell["linked_names"]) > 1 and id(cell) not in seen_cell_ids:
                    seen_cell_ids.add(id(cell))
                    multi_name_cells.append((ci, cell))

            if not multi_name_cells:
                combos = [(hypothese, {})]
            else:
                combos = []
                for combo_idx, names in enumerate(product(*(c["linked_names"] for _, c in multi_name_cells))):
                    override = {ci: name for (ci, _), name in zip(multi_name_cells, names)}
                    label = hypothese if combo_idx == 0 else f"{hypothese or 'variante_1'}_alt_{'_'.join(names)}"
                    combos.append((label, override))

            for combo_hypothese, name_override in combos:
                prev_cell, cand_names_used = None, set()

                def _emit(candidat: str, pct: float) -> None:
                    if _GENERIC_PLACEHOLDER.match(candidat):
                        # En-tête générique ("Candidat RN"/"Candidat LR") ET
                        # aucun wikilien dans la cellule pour CETTE ligne -> le
                        # candidat n'était pas encore connu au moment du sondage,
                        # Wikipedia elle-même ne le précise pas ici. On écarte
                        # plutôt que de publier un faux nom de candidat.
                        warnings.append(f"candidat indéterminé ({candidat!r}) dans {notice_label}")
                        return
                    if candidat in cand_names_used:
                        return
                    cand_names_used.add(candidat)
                    records.append({
                        "notice_id": None, "notice": notice_label, "notice_url": notice_url,
                        "institut": institut, "commanditaire": None,
                        "date_debut": date_debut, "date_fin": date_fin, "date_notice": date_fin,
                        "echantillon": echantillon, "methode": None,
                        "tour": tour, "hypothese": combo_hypothese,
                        "candidat": candidat, "intention": pct,
                    })

                for ci, (cand, cell) in enumerate(zip(candidates, row[n_meta:])):
                    if cell is prev_cell:
                        continue
                    prev_cell = cell
                    if cell["unknown"]:
                        warnings.append(f"template inconnu {cell['unknown']} dans {notice_label}")
                    if len(cell.get("entries", [])) > 1:
                        # Cellule multi-candidats séparés par <hr> (cf. `_HR`) :
                        # un enregistrement par couple valeur/nom. Un segment
                        # sans nom lié n'est PAS attribué à l'en-tête (« Autres »
                        # n'est pas un candidat) : on écarte et on le signale,
                        # la somme de l'hypothèse tranchera.
                        for ent in cell["entries"]:
                            m_pct = re.search(r"(\d{1,3}(?:[.,]\d+)?)", ent["text"])
                            if not m_pct:
                                continue
                            if not ent["linked_names"]:
                                warnings.append(f"segment sans candidat ({ent['text']!r}) "
                                                f"dans {notice_label}")
                                continue
                            _emit(ent["linked_names"][0], float(m_pct.group(1).replace(",", ".")))
                        continue
                    txt = cell["text"]
                    if not txt or txt in ("—", "-"):
                        continue
                    m_pct = re.search(r"(\d{1,3}(?:[.,]\d+)?)", txt)
                    if not m_pct:
                        continue
                    pct = float(m_pct.group(1).replace(",", "."))
                    candidat = cand
                    if ci in name_override:
                        candidat = name_override[ci]
                    elif cell["linked_names"]:
                        # La cellule lie explicitement vers un candidat -> prioritaire
                        # sur l'en-tête. Couvre deux cas : la colonne RN a un en-tête
                        # générique « Candidat RN » tant que le candidat n'est pas
                        # arrêté (le vrai nom n'est que dans la cellule, jamais dans
                        # l'en-tête) ; et les cellules de substitution (colspan>1).
                        candidat = cell["linked_names"][0]
                    elif cell["colspan"] > 1:
                        m_name = _SUBST_NAME.search(txt)
                        span = set(candidates[ci:ci + cell["colspan"]])
                        if m_name:
                            candidat = m_name.group(1).strip()
                        elif len(span) == 1:
                            # Cellule fusionnée SANS nom sous un en-tête fusionné
                            # sur les mêmes colonnes : c'est le candidat de
                            # l'en-tête (« Glucksmann, sauf précision contraire »,
                            # page restructurée début octobre 2026). Les écarter
                            # faisait tomber l'hypothèse sous SUM_LO, donc rejeter
                            # le sondage entier : 8 notices perdues, `gp-pooling`
                            # réduit à 4 sondages.
                            candidat = cand
                        else:
                            warnings.append(f"substitution non identifiée ({txt!r}) dans {notice_label}")
                            continue  # on ne devine pas -> on écarte plutôt qu'on mislabel
                    _emit(candidat, pct)
    return records


# --- Repli : dates manquantes récupérées dans la notice elle-même -----------
# Le texte de cellule wiki n'a pas toujours d'année ; la notice PDF, elle,
# l'a presque toujours (« réalisée ... du 26 au 27 mars 2025 »). Un seul
# téléchargement par NOTICE (pas par ligne) : le nombre de notices distinctes
# à dater est petit (quelques dizaines), même quand des milliers de lignes en
# dépendent.
_PDF_DATE_RANGE = re.compile(r"du\s+(\d{1,2})\s+au\s+(\d{1,2})\s+([A-Za-zÀ-ÿ]+)\s+(\d{4})", re.I)
_PDF_DATE_SINGLE = re.compile(r"\ble\s+(\d{1,2})\s+([A-Za-zÀ-ÿ]+)\s+(\d{4})", re.I)


def _dates_from_notice_pdf(url: str) -> tuple[str | None, str | None]:
    PDF_CACHE.mkdir(parents=True, exist_ok=True)
    dest = PDF_CACHE / (re.sub(r"[^\w.-]", "_", url.rsplit("/", 1)[-1]) or "notice.pdf")
    if not (dest.exists() and dest.stat().st_size > 0):
        try:
            r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
            r.raise_for_status()
            if r.content[:4] != b"%PDF":
                return None, None
            dest.write_bytes(r.content)
        except requests.RequestException:
            return None, None
    try:
        with pdfplumber.open(dest) as pdf:
            text = "\n".join((pg.extract_text() or "") for pg in pdf.pages[:2])
    except Exception:
        return None, None
    m = _PDF_DATE_RANGE.search(text)
    if m:
        d1, d2, mois, an = m.groups()
        return _pdf_iso(d1, mois, an), _pdf_iso(d2, mois, an)
    m = _PDF_DATE_SINGLE.search(text)
    if m:
        d, mois, an = m.groups()
        iso = _pdf_iso(d, mois, an)
        return iso, iso
    return None, None


def fill_missing_dates_from_pdf(df: pd.DataFrame) -> pd.DataFrame:
    """Pour chaque `notice_url` distincte sans date, tente de la récupérer
    dans le PDF de la notice. Ne devine jamais : si la notice n'est pas un
    PDF exploitable, la date reste `None`."""
    df = df.copy()
    missing_urls = df.loc[df["date_debut"].isna(), "notice_url"].dropna().unique()
    for url in missing_urls:
        d1, d2 = _dates_from_notice_pdf(url)
        if d1:
            mask = (df["notice_url"] == url) & df["date_debut"].isna()
            df.loc[mask, "date_debut"] = d1
            df.loc[mask, "date_fin"] = d2
    return df


# --- Orchestration -------------------------------------------------------------
_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")


def _year_from_text(*texts: str | None) -> str | None:
    for t in texts:
        if t:
            m = _YEAR_RE.search(t)
            if m:
                return m.group(0)
    return None


def _section_year_hint(sections: list[dict], s: dict) -> tuple[str | None, bool, bool]:
    """Année trouvée dans le titre de la section ou d'un de ses ancêtres (ex.
    « Année 2021 » > « Second semestre 2021 »), + deux signaux de sûreté pour
    le repli sur l'année de la page :
      - `bounded` : la fenêtre est bornée sans ambiguïté par la publication de
        la liste officielle des candidats ou le premier tour (toujours à
        quelques semaines du scrutin, donc dans l'année de l'élection) ;
      - `unsafe` : la section est explicitement « avant » (publication, 1er
        tour, primaires...) -> peut déborder de plusieurs mois voire années
        sur l'AVANT de l'élection (vérifié : un sondage Macron-Le Pen "avant
        le premier tour" daté juin 2021 dans son propre texte se faisait
        écraser en 2022 par un repli page-année trop large côté "2e tour").
    `unsafe` l'emporte toujours sur `bounded`/tour Deuxième tour : mieux vaut
    une date manquante qu'une mauvaise année."""
    num = s["number"]
    ancestors = [_strip_accents(o["line"]).lower() for o in sections
                if o["number"] == num or num.startswith(o["number"] + ".")]
    bounded = any("apres" in a for a in ancestors)
    unsafe = any("avant" in a for a in ancestors)
    raw_ancestors = [o["line"] for o in sections
                     if o["number"] == num or num.startswith(o["number"] + ".")]
    return _year_from_text(*raw_ancestors), bounded, unsafe


_TITRE_PERIODE = re.compile(r"^\s*(?:(?:ann[ée]es?\s+)?\d{4}(?:\s*-\s*\d{4})?|[A-Za-zÀ-ÿ]+\s+\d{4})\s*$", re.I)


def _titre_hypothese(sections: list[dict], s: dict) -> str:
    """Titre de section servant d'hypothèse de 2nd tour, en remontant les
    sous-sections purement chronologiques (« 2012 », « 2011 » sous « François
    Hollande - Nicolas Sarkozy », pages 2002-2012) : sinon un même duel est
    coupé en deux hypothèses « 2012 » et « 2011 »."""
    num = s["number"]
    while _TITRE_PERIODE.match(s["line"]) and "." in num:
        num = num.rsplit(".", 1)[0]
        parent = next((o for o in sections if o["number"] == num), None)
        if parent is None:
            break
        s = parent
    return s["line"]


def desambiguise_notices(df: pd.DataFrame) -> pd.DataFrame:
    """Le libellé `notice` (« institut + texte de date ») sert d'IDENTIFIANT de
    sondage en aval (agrégation par sondage, champ `polls` des snapshots,
    détection du rejeu). Deux notices distinctes du même institut aux mêmes
    dates le partagent (OpinionWay 13-14 octobre 2026 : un sondage à 3
    hypothèses et un à champ unique, deux PDF) et étaient fusionnées en un seul
    sondage. Seuls les libellés en collision reçoivent le n° de notice tiré de
    l'URL — les autres restent inchangés, pour ne pas faire « disparaître » des
    sondages déjà publiés."""
    urls = df.groupby("notice")["notice_url"].nunique()
    for label in urls[urls > 1].index:
        mask = df["notice"] == label
        for k, url in enumerate(df.loc[mask, "notice_url"].dropna().unique(), start=1):
            m = re.search(r"/(\d+)-[^/]*$", url)
            num = m.group(1) if m else str(k)
            df.loc[mask & (df["notice_url"] == url), "notice"] = f"{label} n°{num}"
    return df


def doublons_de_notice(df: pd.DataFrame) -> list[str]:
    """Un même PDF de notice publié sous PLUSIEURS libellés dans un même tour :
    presque toujours un sondage republié dans un tableau annexe de la page
    (c'est ainsi qu'est apparue l'hypothèse à 200 %). Signalé, pas corrigé : on
    ne sait pas à coup sûr laquelle des deux lignes est la mesure de référence."""
    g = (df.dropna(subset=["notice_url"])
           .groupby(["tour", "notice_url"])["notice"].unique())
    return [f"même notice sous {len(v)} libellés ({tour}) : {', '.join(sorted(v))}"
            for (tour, _), v in g.items() if len(v) > 1]


def build_dataset(page: str = DEFAULT_PAGE, pdf_date_fallback: bool = True,
                  url_page_repli: bool = False) -> tuple[pd.DataFrame, dict]:
    """Renvoie (intentions, rapport). `intentions` respecte `schema.COLUMNS`.

    `url_page_repli` : pages 2002-2012, où le sondeur n'est pas lié à une
    notice -> `notice_url` = l'URL de la page Wikipedia elle-même (seule
    source vérifiable). Jamais pour 2027 : une notice sans lien y reste une
    anomalie que `schema.validate` doit faire remonter."""
    url_repli = ("https://fr.wikipedia.org/wiki/" + page.replace(" ", "_")
                 if url_page_repli else None)
    sections = fetch_sections(page)
    page_year = _year_from_text(page)  # sûr en repli SEULEMENT pour le 2e tour
                                        # (toujours dans l'année de l'élection ;
                                        # le 1er tour, lui, déborde sur l'année
                                        # précédente -> jamais deviné pour lui).
    warnings: list[str] = []
    all_records: list[dict] = []
    n_tables = 0

    for s, tour in leaf_sections(sections):
        wt = fetch_section_wikitext(page, s["index"])
        section_year, bounded, unsafe = _section_year_hint(sections, s)
        for grid, boite_titre, legende in parse_wikitables_avec_legende(wt):
            if boite_titre and _EXCLUDE_BOITE.search(boite_titre):
                warnings.append(f"tableau écarté (hors contrat) : {boite_titre!r}")
                continue
            n_tables += 1
            hyp_defaut = (boite_titre or _titre_hypothese(sections, s)) if tour == "Deuxième tour" else None
            year_hint = _year_from_text(boite_titre) or section_year
            if year_hint is None and not unsafe and (tour == "Deuxième tour" or bounded):
                year_hint = page_year
            all_records.extend(extract_notices(grid, tour, hyp_defaut, warnings, year_hint,
                                               legende, url_repli))

    df = pd.DataFrame(all_records)
    if df.empty:
        return schema.empty(), {"n_tables": n_tables, "n_raw": 0, "n_kept": 0,
                                "n_rejected_groups": 0, "warnings": warnings}

    if page_year:
        # Toutes les présidentielles ont lieu en avril-mai : un sondage daté
        # après fin mai de l'année de la page vient d'un repli d'année erroné
        # (ex. 2012 : « LH2 7 mai » d'une section 2011 sans année) -> sans date.
        apres = df["date_fin"].notna() & (df["date_fin"] > f"{page_year}-05-31")
        for n in sorted(df.loc[apres, "notice"].unique()):
            warnings.append(f"date postérieure au scrutin, retirée : {n}")
        df.loc[apres, ["date_debut", "date_fin", "date_notice"]] = None

    df = desambiguise_notices(df)
    warnings.extend(doublons_de_notice(df[df["notice_url"] != url_repli] if url_repli else df))

    # garde-fou somme ~100% PAR (notice, hypothese, tour) — tolérance resserrée
    g = df.groupby(["notice", "hypothese", "tour"], dropna=False)["intention"].sum()
    bad = set(g[(g < SUM_LO) | (g > SUM_HI)].index)
    keep_mask = ~df.set_index(["notice", "hypothese", "tour"]).index.isin(bad)
    kept = df[keep_mask].reset_index(drop=True)

    if pdf_date_fallback:
        n_before = kept["date_debut"].isna().sum()
        kept = fill_missing_dates_from_pdf(kept)
        n_filled = n_before - kept["date_debut"].isna().sum()
    else:
        n_filled = 0

    intentions = kept[list(schema.COLUMNS)]
    schema.validate(intentions)
    report = {"n_tables": n_tables, "n_raw": len(df), "n_kept": len(intentions),
             "n_rejected_groups": len(bad), "n_dates_filled_from_pdf": n_filled,
             "rejected": sorted(bad, key=lambda t: tuple(str(x) for x in t))[:20],
             "warnings": warnings}
    return intentions, report


def write_dataset(intentions: pd.DataFrame, out: Path = DEFAULT_OUT) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    intentions.to_csv(out, index=False)
    return out


# --- Garde-fou : sondages publiés hier, absents aujourd'hui ------------------
# `--min-sondages` ne voit qu'un effondrement TOTAL. L'incident du 2026-10-04
# (en-tête Glucksmann fusionné) était PARTIEL : 8 sondages perdus, assez restant
# pour passer le seuil, `gp-pooling` publié sur 4 sondages. Ce contrôle compare
# aux notices que le DERNIER snapshot de chaque modèle déclare avoir consommées
# (champ `polls`) — aucun état à tenir, le site publié est la référence.
# Une disparition isolée est légitime (sondage corrigé ou retiré sur Wikipedia,
# libellé de date rectifié) : simple avertissement. Au-delà de `max_frac`, c'est
# le parsing qui a cassé : on refuse d'écrire.
MAX_FRAC_DISPARUES = 0.2


def notices_du_dernier_snapshot(snapshots_dir: Path) -> set[str]:
    notices: set[str] = set()
    for mdir in sorted(p for p in Path(snapshots_dir).iterdir() if p.is_dir()):
        dates = sorted(p for p in mdir.glob("[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9].json"))
        if not dates:
            continue
        try:
            snap = json.loads(dates[-1].read_text())
        except (OSError, ValueError):
            continue
        notices |= {p["notice"] for p in snap.get("polls", []) if p.get("notice")}
    return notices


def notices_disparues(intentions: pd.DataFrame, snapshots_dir: Path) -> tuple[set[str], int]:
    """(notices publiées absentes de l'extraction du jour, nb de notices publiées)."""
    ref = notices_du_dernier_snapshot(snapshots_dir)
    presentes = set() if intentions.empty else set(intentions["notice"].unique())
    return ref - presentes, len(ref)


_INSTITUT_INCONNU = re.compile(r"institut non reconnu '(.*)' -> notice écartée")
# lignes de RAPPEL insérées dans les tableaux, pas des sondeurs
_PAS_UN_SONDEUR = re.compile(r"^\s*(r[ée]sultats?|moyenne|rappel|$)", re.I)


def sondeurs_inconnus(warnings: list[str]) -> list[str]:
    """Libellés de la colonne Sondeur que `detect_institut` ne reconnaît pas,
    hors lignes de rappel (« Résultats officiels »). Leurs sondages sont écartés :
    c'est la bonne dégradation (on ne sait pas distinguer un nouvel institut
    d'une ligne parasite), mais elle doit se voir."""
    noms = {m.group(1) for w in warnings if (m := _INSTITUT_INCONNU.search(w))}
    return sorted(n for n in noms if not _PAS_UN_SONDEUR.match(n))


def _abandon(msg: str) -> None:
    """Garde-fou d'ingestion : rien n'est écrit, l'étape échoue, alerte + issue.
    Le workflow fait tourner les modèles sur le CSV de la veille."""
    from pipeline.alertes import signale
    signale("ingestion", "ingestion Wikipédia abandonnée",
            msg + "\n\nLes modèles ont tourné sur le CSV précédent (sondages de la veille). "
                  "Cause probable : mise en page de la page Wikipédia modifiée.")
    raise SystemExit(msg)


def _annotation(niveau: str, msg: str) -> None:
    """Annotation visible dans le résumé du run GitHub Actions (et un simple
    print en local) : un avertissement noyé dans 200 lignes de log n'est lu par
    personne, le job restant vert."""
    print(f"::{niveau}::{msg}" if os.environ.get("GITHUB_ACTIONS") else f"[{niveau}] {msg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", default=DEFAULT_PAGE)
    ap.add_argument("--out", default=None, help="chemin CSV de sortie (défaut : déduit du nom de page)")
    ap.add_argument("--min-sondages", type=int, default=0,
                    help="échoue (code 1) SANS écrire si moins de N sondages sont "
                         "extraits — garde-fou du job quotidien contre une "
                         "dégradation silencieuse du parsing Wikipedia")
    ap.add_argument("--snapshots", default=None,
                    help="dossier des snapshots publiés (ex. docs/data) : échoue SANS "
                         "écrire si plus de --max-disparues des sondages qu'ils "
                         "déclarent ont disparu de l'extraction")
    ap.add_argument("--max-disparues", type=float, default=MAX_FRAC_DISPARUES)
    ap.add_argument("--url-page-repli", action="store_true",
                    help="pages 2002-2012 : notice_url = URL de la page quand le sondeur n'est pas lié")
    args = ap.parse_args()

    intentions, report = build_dataset(args.page, url_page_repli=args.url_page_repli)

    # Vérifier AVANT d'écrire : la source est une page wiki éditable par
    # n'importe qui, et un changement de gabarit ou un renommage de section
    # ferait tomber l'extraction à quelques sondages sans lever d'erreur. Sans
    # ce contrôle, le CSV serait écrasé puis `model.run` publierait un snapshot
    # calculé sur presque rien — une régression invisible, en ligne.
    n = 0 if intentions.empty else int(intentions["notice"].nunique())
    if args.min_sondages and n < args.min_sondages:
        _abandon(
            f"ABANDON : {n} sondages extraits, minimum attendu {args.min_sondages}. "
            f"Le fichier existant n'a PAS été écrasé. Vérifier la page « {args.page} » "
            f"(gabarit modifié ?) et {len(report['warnings'])} avertissement(s) de parsing.")

    if args.snapshots and Path(args.snapshots).is_dir():
        disparues, n_ref = notices_disparues(intentions, Path(args.snapshots))
        if disparues:
            liste = "; ".join(sorted(disparues))
            if n_ref and len(disparues) / n_ref > args.max_disparues:
                _abandon(
                    f"ABANDON : {len(disparues)}/{n_ref} sondages publiés ont disparu de "
                    f"l'extraction (seuil {args.max_disparues:.0%}). Le fichier existant "
                    f"n'a PAS été écrasé. Disparus : {liste}")
            _annotation("warning", f"{len(disparues)} sondage(s) publié(s) absent(s) de "
                                   f"l'extraction du jour : {liste}")
    inconnus = sondeurs_inconnus(report["warnings"])
    if inconnus:
        from pipeline.alertes import signale
        signale("sondeurs-inconnus", "ingestion : sondeurs non reconnus",
                "Sondages ÉCARTÉS de l'extraction faute d'institut reconnu (les modèles "
                "tournent sans eux) :\n\n" + "\n".join(f"- {x}" for x in inconnus)
                + "\n\nSi c'est un institut, l'ajouter à `INSTITUT_PATTERNS` "
                  "(sondages/parse_pdf.py) ; les modèles savent déjà traiter un institut "
                  "sans historique (repli sur la moyenne des instituts).", niveau="warning")
    if report["warnings"]:
        _annotation("notice", f"{len(report['warnings'])} avertissement(s) de parsing "
                              f"Wikipedia (détail dans le log de l'étape)")

    out_path = Path(args.out) if args.out else DEFAULT_OUT
    out = write_dataset(intentions, out_path)

    # Retraits officiels : page 2027 seulement (les autres années sont closes).
    # Un échec ici ne doit pas faire perdre les sondages du jour : on garde le
    # fichier de la veille et on le signale.
    if args.page == DEFAULT_PAGE and out_path == DEFAULT_OUT:
        from sondages.retraits import maj_retraits
        try:
            r = maj_retraits(fetch_page_wikitext(args.page), intentions["candidat"].unique(),
                             out_path.with_name("retraits_2027.csv"))
            print("Retraits officiels : "
                  + (", ".join(f"{c} ({d})" for c, d in zip(r["candidat"], r["date"])) or "aucun"))
        except Exception as e:
            from pipeline.alertes import signale
            signale("retraits", "retraits de candidature non lus",
                    f"Lecture impossible ({e!r}) : la liste de la veille est conservée.",
                    niveau="warning")

    print(f"{report['n_tables']} tableaux, {report['n_raw']} lignes brutes -> "
          f"{report['n_kept']} retenues ({report['n_rejected_groups']} groupes "
          f"rejetés pour somme hors [{SUM_LO},{SUM_HI}]).")
    if report["rejected"]:
        print("Rejetés (échantillon) :")
        for k in report["rejected"]:
            print(f"  {k}")
    if report["warnings"]:
        print(f"\n{len(report['warnings'])} avertissements (templates inconnus / "
              f"substitutions non identifiées) :")
        for w in report["warnings"][:20]:
            print(f"  {w}")
    if not intentions.empty:
        print(f"\n{intentions['notice'].nunique()} sondages, "
              f"{intentions['candidat'].nunique()} candidats distincts, "
              f"{intentions['institut'].nunique()} instituts.")
        print(intentions.groupby("institut").size().sort_values(ascending=False).to_string())
    print(f"\nÉcrit : {out}")


if __name__ == "__main__":
    main()
