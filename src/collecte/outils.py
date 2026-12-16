"""Utilitaires HTTP et journalisation pour les scripts de collecte."""
import logging
import random
import time
from datetime import datetime
from urllib import robotparser
from urllib.parse import urlparse

import requests

import config


def creer_logger(nom: str) -> logging.Logger:
    """Logger qui écrit à l'écran ET dans logs/<nom>_<date>.log."""
    config.LOGS.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(nom)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
    fichier = logging.FileHandler(config.LOGS / f"{nom}_{datetime.now():%Y%m%d}.log", encoding="utf-8")
    fichier.setFormatter(fmt)
    ecran = logging.StreamHandler()
    ecran.setFormatter(fmt)
    logger.addHandler(fichier)
    logger.addHandler(ecran)
    return logger


def creer_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": config.USER_AGENT, "Accept-Language": "fr-FR,fr;q=0.9"})
    return s


def pause():
    """Pause polie entre deux requêtes (au moins DELAI_MIN_S secondes)."""
    time.sleep(random.uniform(config.DELAI_MIN_S, config.DELAI_MAX_S))


def get_avec_reprises(session, url, logger, params=None):
    """Requête GET avec gestion des reprises sur codes 429 et 5xx."""
    for essai in range(1, config.MAX_ESSAIS + 1):
        try:
            rep = session.get(url, params=params, timeout=config.TIMEOUT_S)
        except requests.RequestException as e:
            logger.warning("Erreur réseau (%s) essai %d/%d : %s", url, essai, config.MAX_ESSAIS, e)
            time.sleep(2 ** essai)
            continue
        if rep.status_code == 429 or rep.status_code >= 500:
            attente = rep.headers.get("Retry-After")
            attente = int(attente) if attente and attente.isdigit() else 2 ** (essai + 1)
            logger.warning("HTTP %d sur %s : attente %d s (essai %d/%d)",
                           rep.status_code, url, attente, essai, config.MAX_ESSAIS)
            time.sleep(attente)
            continue
        return rep
    logger.error("Abandon après %d essais : %s", config.MAX_ESSAIS, url)
    return None


def robots_autorise(session, url, logger):
    """Vérifie l'autorisation dans robots.txt (True, False ou None)."""
    p = urlparse(url)
    robots_url = f"{p.scheme}://{p.netloc}/robots.txt"
    try:
        rep = session.get(robots_url, timeout=config.TIMEOUT_S)
    except requests.RequestException as e:
        logger.warning("robots.txt illisible (%s) : %s", robots_url, e)
        return None
    if rep.status_code != 200:
        logger.warning("robots.txt : HTTP %d pour %s", rep.status_code, robots_url)
        return None
    rp = robotparser.RobotFileParser()
    rp.parse(rep.text.splitlines())
    autorise = rp.can_fetch(config.USER_AGENT, url)
    logger.info("robots.txt : %s -> %s", url, "autorisé" if autorise else "INTERDIT")
    return autorise
