"""Vérification de l'accès HTTP et de robots.txt pour Geofabrik Maroc."""
from urllib.robotparser import RobotFileParser

import requests

import config
import outils

BASE = "https://download.geofabrik.de"
PAGE = BASE + "/africa/morocco/index.html"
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
        log.warning("Arrêt de la source, vérifier la réponse avant toute suite.")
        return None
    return rep.text


def main():
    log = outils.creer_logger("00_check_access")
    log.info("User-Agent : %s", config.USER_AGENT)
    log.info("Vérification préalable des sources.")
    log.info("Geofabrik : données OpenStreetMap sous ODbL 1.0. Aucune archive demandée.")
    with outils.creer_session() as session:
        texte = lire(session, BASE + "/robots.txt", log)
        if not texte or "user-agent:" not in texte.lower():
            log.warning("Règles indisponibles, arrêt.")
            return 1
        regles = RobotFileParser()
        regles.parse(texte.splitlines())
        log.info("robots.txt : %s", " ".join(texte.split()))
        if not regles.can_fetch(config.USER_AGENT, PAGE):
            log.warning("Page Maroc interdite, arrêt.")
            return 1
        log.info("Page Maroc autorisée par robots.txt.")
        page = lire(session, PAGE, log)
        if not page or "morocco" not in page.lower():
            log.warning("Page Maroc non confirmée.")
            return 1
        log.info("Page Maroc confirmée.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
