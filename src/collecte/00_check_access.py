"""Vérification de l'accès HTTP et de robots.txt pour Geofabrik, Glovo et TripAdvisor."""
from urllib.robotparser import RobotFileParser

import requests

import config
import outils

SOURCES = [
    ("Geofabrik Maroc (OSM)", "https://download.geofabrik.de", "/africa/morocco/index.html"),
    ("Glovo Maroc", config.GLOVO_BASE, "/fr/ma/casablanca/categories/restaurants_1"),
    ("TripAdvisor Maroc", "https://www.tripadvisor.fr", "/Restaurants-g293732-Casablanca_Casablanca_Settat.html"),
]
SIGNES = ("captcha", "access denied", "datadome", "are you a robot",
          "unusual traffic", "verify you are human", "cf-chl", "just a moment")


def lire(session, url, log):
    """Un seul essai, sans redirection ni nouvelle tentative."""
    outils.pause()
    try:
        rep = session.get(url, timeout=config.TIMEOUT_S, allow_redirects=False)
    except requests.RequestException as erreur:
        log.error("Arrêt réseau sur %s (%s)", url, type(erreur).__name__)
        return None
    indices = [mot for mot in SIGNES if mot in rep.text.lower()]
    log.info("%s HTTP %d | %d caractères | indices : %s",
             url, rep.status_code, len(rep.text), indices)
    if rep.status_code != 200 or indices:
        log.warning("Arrêt de la source (%s), aucun contournement effectué.", rep.status_code)
        return None
    return rep.text


def verifier_source(session, nom, base, chemin, log):
    """Contrôle robots.txt puis réalise un unique test HTTP sur la page cible."""
    log.info("--- %s ---", nom)
    texte = lire(session, base + "/robots.txt", log)
    if texte and "user-agent:" in texte.lower():
        regles = RobotFileParser()
        regles.parse(texte.splitlines())
        autorise = regles.can_fetch(config.USER_AGENT, base + chemin)
        log.info("robots.txt (%s) : %s", nom, "autorisé" if autorise else "INTERDIT")
        if not autorise:
            log.warning("Page interdite par robots.txt pour %s, arrêt.", nom)
            return False
    else:
        log.warning("robots.txt indisponible ou bloqué pour %s.", nom)
    page = lire(session, base + chemin, log)
    return page is not None


def main():
    log = outils.creer_logger("00_check_access")
    log.info("User-Agent : %s", config.USER_AGENT)
    log.info("Vérification préalable des sources (Geofabrik ODbL 1.0, Glovo, TripAdvisor).")
    statuts = {}
    with outils.creer_session() as session:
        for nom, base, chemin in SOURCES:
            statuts[nom] = verifier_source(session, nom, base, chemin, log)
    log.info("Synthèse des contrôles d'accès : %s", statuts)
    return 0 if statuts.get("Geofabrik Maroc (OSM)", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
