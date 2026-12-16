"""Collecte des listes publiques de restaurants Glovo Maroc."""
import argparse
import re
from datetime import datetime
from urllib.parse import urljoin

import pandas as pd
from bs4 import BeautifulSoup

import config
import logique
import outils


def decouvrir_categories(session, ville, log):
    """Liste des liens de sous-catégories (types de cuisine) disponibles pour une ville."""
    url = config.GLOVO_BASE + config.GLOVO_PAGE_CATEGORIES.format(ville=ville)
    rep = outils.get_avec_reprises(session, url, log)
    if rep is None or rep.status_code != 200:
        log.error("Page des catégories inaccessible pour %s (HTTP %s).", ville, getattr(rep, "status_code", "-"))
        return []
    soup = BeautifulSoup(rep.text, "html.parser")
    liens = sorted({a["href"] for a in soup.find_all("a", href=True)
                    if "/categories/restaurants_1?type=" in a["href"]})
    log.info("%s : %d catégories détectées", ville, len(liens))
    return liens


def collecter_categorie(session, ville, href, max_pages, save_html, log):
    slug = href.split("type=")[-1].split("_")[0]
    label = config.CUISINE_LABELS.get(slug, slug.capitalize())
    base = urljoin(config.GLOVO_BASE, href)
    vus, lignes = set(), []

    for page in range(1, max_pages + 1):
        url = base if page == 1 else f"{base}&page={page}"
        rep = outils.get_avec_reprises(session, url, log)
        if rep is None:
            break
        if rep.status_code != 200:
            log.warning("%s/%s page %d : HTTP %d -> arrêt de cette catégorie", ville, slug, page, rep.status_code)
            break
        if save_html:
            dossier = config.GLOVO_HTML / ville
            dossier.mkdir(parents=True, exist_ok=True)
            (dossier / f"{slug}_p{page}.html").write_text(rep.text, encoding="utf-8")

        fiches = logique.extraire_cartes_glovo(rep.text, config.GLOVO_BASE)
        nouvelles = [f for f in fiches if f["url_glovo"] not in vus]
        log.info("%s/%s page %d : %d fiches, %d nouvelles", ville, slug, page, len(fiches), len(nouvelles))
        if not nouvelles:
            if page > 1:
                log.info("   page %d n'apporte rien de nouveau : fin de la pagination (ou pagination non supportée)", page)
            break
        for f in nouvelles:
            vus.add(f["url_glovo"])
            f.update({"ville": ville.capitalize(), "categorie_glovo": label, "page": page,
                      "date_collecte": datetime.now().isoformat(timespec="seconds")})
            lignes.append(f)
        outils.pause()
    return slug, lignes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--villes", nargs="+", default=config.VILLES_GLOVO)
    ap.add_argument("--max-pages", type=int, default=config.MAX_PAGES)
    ap.add_argument("--save-html", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--test", action="store_true", help="1 ville, 1 catégorie, 2 pages")
    args = ap.parse_args()

    log = outils.creer_logger("01_scrape_glovo")
    session = outils.creer_session()
    config.GLOVO_PARTS.mkdir(parents=True, exist_ok=True)
    log.info("User-Agent : %s", config.USER_AGENT)

    villes = args.villes[:1] if args.test else args.villes
    max_pages = 2 if args.test else args.max_pages

    if outils.robots_autorise(session, config.GLOVO_BASE + config.GLOVO_PAGE_CATEGORIES.format(ville=villes[0]), log) is False:
        log.error("robots.txt interdit cette URL : arrêt de la collecte.")
        return

    for ville in villes:
        categories = decouvrir_categories(session, ville, log)
        if args.test:
            categories = categories[:1]
        for href in categories:
            slug = href.split("type=")[-1].split("_")[0]
            fichier = config.GLOVO_PARTS / f"{ville}__{re.sub(r'[^a-z0-9-]', '', slug)}.csv"
            if fichier.exists() and not args.force and not args.test:
                log.info("déjà collecté : %s (utiliser --force pour refaire)", fichier.name)
                continue
            _, lignes = collecter_categorie(session, ville, href, max_pages, args.save_html, log)
            if lignes:
                pd.DataFrame(lignes).to_csv(fichier if not args.test else fichier.with_suffix(".test.csv"),
                                            index=False, encoding="utf-8-sig")
            outils.pause()

    # ----------------------------------------------------------------- assemblage + contrôles
    parts = [pd.read_csv(f) for f in sorted(config.GLOVO_PARTS.glob("*.csv")) if not f.name.endswith(".test.csv")]
    if args.test:
        parts = [pd.read_csv(f) for f in sorted(config.GLOVO_PARTS.glob("*.test.csv"))]
    if not parts:
        log.error("Aucune donnée collectée. Regardez le journal (HTTP 403 ? pagination ? page vide ?).")
        return
    brut = pd.concat(parts, ignore_index=True)
    df = logique.agreger_glovo(brut)

    sortie = config.GLOVO_RAW if not args.test else config.GLOVO_RAW.with_name("glovo_raw_TEST.csv")
    df.to_csv(sortie, index=False, encoding="utf-8-sig")

    log.info("=" * 60)
    log.info("Sauvegardé : %s", sortie)
    log.info("Restaurants uniques : %d", len(df))
    log.info("Par ville :\n%s", df["ville"].value_counts().to_string())
    log.info("Avec une note : %d (%.0f %%)", df["note_pct"].notna().sum(), 100 * df["note_pct"].notna().mean())
    log.info("Fiches avec bandeau promo (nom correctement ignoré) : %d", int(df["bandeau_promo"].sum()))
    log.info("Avis plafonnés ou arrondis (10k+, 1,2k) : %d", int((df["avis_approx"] == True).sum()))  # noqa: E712
    if df["note_pct"].notna().any():
        log.info("note_pct :\n%s", df["note_pct"].describe().round(1).to_string())
    log.info("CONTRÔLE MANUEL : ouvrez le fichier et comparez 10 lignes (colonne texte_brut) avec le site.")
    log.info("Si 'nom' est faux ou vide, la structure de la page diffère : ajustez logique.parser_fiche_glovo.")


if __name__ == "__main__":
    main()
