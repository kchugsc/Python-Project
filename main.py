from __future__ import annotations
from collections import Counter
from datetime import datetime
import html
import json
import logging
from pathlib import Path
import re
import urllib.error
import urllib.parse
import urllib.request
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
import xmltodict
from Author import Author
from Corpus import Corpus
from Document import Document, HackerNewsDocument, ArxivDocument, DocumentFactory
from SearchEngine import SearchEngine

DATA_DIR = Path("data")
CORPUS_FILE = DATA_DIR / "corpus.csv"

HN_API_URL = "https://hn.algolia.com/api/v1/search"
ARXIV_API_URL = "http://export.arxiv.org/api/query"

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_date(date_val: str | int | float | None) -> datetime:
    """Convertit une chaîne ou un timestamp en objet datetime.

    Gère les chaînes ISO 8601 (ex. '2021-08-09T08:19:54Z') et les timestamps Unix.
    En cas d'échec ou d'absence, retourne la date courante.
    """
    if date_val is None:
        return datetime.now()

    if isinstance(date_val, (int, float)):
        try:
            return datetime.fromtimestamp(date_val)
        except Exception:
            return datetime.now()

    if isinstance(date_val, str):
        clean_str = date_val.strip().replace("Z", "+00:00")
        try:
            return datetime.fromisoformat(clean_str)
        except Exception:
            pass
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%d/%m/%Y"):
            try:
                return datetime.strptime(clean_str, fmt)
            except ValueError:
                continue

    return datetime.now()


def clean_text(raw_text: str) -> str:
    """Nettoie le texte : décode les entités HTML, supprime les balises et normalise les espaces"""
    if not raw_text:
        return ""
    text = html.unescape(raw_text)
    text = re.sub(r"<[^>]+>", " ", text)
    return " ".join(text.split())


def fetch_hacker_news_documents(query: str = "climate", hits_per_page: int = 50,) -> list[Document]:
    """Récupère des articles depuis Hacker News et les instancie en objets HackerNewsDocument"""
    params = urllib.parse.urlencode({
        "query": query,
        "tags": "story",
        "hitsPerPage": hits_per_page,
    })
    url = f"{HN_API_URL}?{params}"
    logger.info("Interrogation de l'API Hacker News : %s", url)

    try:
        with urllib.request.urlopen(url) as response:
            data = json.load(response)
    except urllib.error.URLError as e:
        logger.error("Erreur lors de la requête Hacker News : %s", e)
        return []

    hits = data.get("hits", [])
    logger.info("Hacker News : %d documents récupérés.", len(hits))

    documents: list[Document] = []
    for hit in hits:
        titre = clean_text(hit.get("title") or "")
        auteur = (hit.get("author") or "Inconnu").strip()
        date_obj = parse_date(hit.get("created_at") or hit.get("created_at_i"))

        item_url = hit.get("url") or f"https://news.ycombinator.com/item?id={hit.get('objectID', '')}"

        texte_brut = hit.get("story_text") or hit.get("title") or ""
        texte = clean_text(texte_brut)
        nb_comments = int(hit.get("num_comments") or 0)

        doc = DocumentFactory.create_document(
            doc_type="Hacker News",
            titre=titre,
            auteur=auteur,
            date=date_obj,
            url=item_url,
            texte=texte,
            nb_comments=nb_comments,
        )
        documents.append(doc)

    return documents


def fetch_arxiv_documents(search_query: str = "all:climate",start: int = 0,max_results: int = 5,) -> list[Document]:
    """Récupère des articles depuis arXiv et les instancie en objets ArxivDocument"""
    params = urllib.parse.urlencode({
        "search_query": search_query,
        "start": start,
        "max_results": max_results,
    })
    url = f"{ARXIV_API_URL}?{params}"
    logger.info("Interrogation de l'API arXiv : %s", url)

    try:
        with urllib.request.urlopen(url) as response:
            raw_data = response.read()
            data = xmltodict.parse(raw_data)
    except (urllib.error.URLError, Exception) as e:
        logger.error("Erreur lors de la requête arXiv : %s", e)
        return []

    entries = data.get("feed", {}).get("entry", [])
    if isinstance(entries, dict):
        entries = [entries]

    logger.info("arXiv : %d documents récupérés.", len(entries))

    documents: list[Document] = []
    for entry in entries:
        titre = clean_text(entry.get("title") or "")

        raw_authors = entry.get("author", [])
        co_auteurs: list[str] = []
        if isinstance(raw_authors, list):
            auteurs_list = [a.get("name", "") for a in raw_authors if isinstance(a, dict) and a.get("name")]
            auteur = auteurs_list[0] if auteurs_list else "Inconnu"
            co_auteurs = auteurs_list[1:] if len(auteurs_list) > 1 else []
        elif isinstance(raw_authors, dict):
            auteur = raw_authors.get("name", "Inconnu")
        elif isinstance(raw_authors, str):
            auteur = raw_authors
        else:
            auteur = "Inconnu"

        date_obj = parse_date(entry.get("published") or entry.get("updated"))
        item_url = entry.get("id") or ""
        texte = clean_text(entry.get("summary") or "")

        doc = DocumentFactory.create_document(
            doc_type="Arxiv",
            titre=titre,
            auteur=auteur,
            date=date_obj,
            url=item_url,
            texte=texte,
            co_auteurs=co_auteurs,
        )
        documents.append(doc)

    return documents


def build_id2doc(documents: list[Document]) -> dict[int, Document]:
    """Indexe une liste de documents dans un dictionnaire `id2doc`, chaque document est associé à un identifiant entier unique généré au fur et à mesure
    """
    id2doc: dict[int, Document] = {}
    for doc in documents:
        doc_id = len(id2doc)
        id2doc[doc_id] = doc
    return id2doc


def build_authors(id2doc: dict[int, Document]) -> dict[str, Author]:
    """Construit le dictionnaire `id2aut` des auteurs à partir des documents indexés"""
    id2aut: dict[str, Author] = {}
    for doc_id, doc in id2doc.items():
        author_name = doc.auteur
        if author_name not in id2aut:
            id2aut[author_name] = Author(author_name)
        id2aut[author_name].add(doc, doc_id)
    return id2aut


def afficher_stats_auteur(id2aut: dict[str, Author], nom_auteur: str) -> None:
    """Affiche le nombre de documents produits et la taille moyenne des documents d'un auteur"""
    auteur = id2aut.get(nom_auteur)
    if auteur is None:
        correspondances = [
            a for nom, a in id2aut.items() if nom_auteur.lower() in nom.lower()
        ]
        if len(correspondances) == 1:
            auteur = correspondances[0]
        elif len(correspondances) > 1:
            noms = ", ".join(a.name for a in correspondances)
            print(f"Plusieurs auteurs correspondent à '{nom_auteur}' : {noms}")
            auteur = correspondances[0]
        else:
            print(f"L'auteur '{nom_auteur}' est introuvable dans le corpus.")
            return

    auteur.afficher_statistiques()


def id2doc_to_dataframe(id2doc: dict[int, Document]) -> pd.DataFrame:
    """Convertit le dictionnaire id2doc en DataFrame pandas"""
    lignes = []
    for doc_id, doc in id2doc.items():
        date_iso = doc.date.isoformat() if isinstance(doc.date, datetime) else str(doc.date)
        lignes.append({
            "id": doc_id,
            "titre": doc.titre,
            "auteur": doc.auteur,
            "date": date_iso,
            "url": doc.url,
            "texte": doc.texte,
            "origine": doc.origine,
        })
    return pd.DataFrame(lignes)


def save_corpus(df: pd.DataFrame, filepath: Path | str = CORPUS_FILE) -> Path:
    """Sauvegarde le DataFrame au format CSV"""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, sep=";", encoding="utf-8")
    logger.info("Corpus sauvegardé dans %s (%d lignes)", path, len(df))
    return path


def load_corpus(filepath: Path | str = CORPUS_FILE) -> pd.DataFrame:
    """Charge un corpus sauvegardé depuis un fichier CSV"""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Le fichier de corpus '{path}' n'existe pas.")
    try:
        df = pd.read_csv(path, sep=";", encoding="utf-8")
        if len(df.columns) <= 1:
            df = pd.read_csv(path, sep="\t", encoding="utf-8")
    except Exception:
        df = pd.read_csv(path, sep="\t", encoding="utf-8")
    logger.info("Corpus chargé depuis %s (%d lignes)", path, len(df))
    return df


def is_csv_populated(filepath: Path | str = CORPUS_FILE) -> bool:
    """Vérifie si le fichier CSV existe et contient au moins une ligne de données"""
    path = Path(filepath)
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        df = load_corpus(path)
        return not df.empty
    except Exception:
        return False


def construire_vocab(corpus: Corpus) -> dict[str, dict[str, int]]:
    """Construit le dictionnaire vocab trié par ordre alphabétique sans doublons (TD 7 - 1.1).

    Chaque clef est un mot et sa valeur est un dictionnaire contenant :
    - 'id' : identifiant entier unique du mot (indice de colonne dans les matrices),
    - 'total_occurrences' : nombre total d'occurrences dans le corpus (rempli en 1.3),
    - 'nb_documents' : nombre de documents contenant ce mot (rempli en 1.3).
    """
    ensemble_mots: set[str] = set()
    for doc in corpus.id2doc.values():
        mots = Corpus.nettoyer_texte(doc.texte).split()
        ensemble_mots.update(mots)

    vocab: dict[str, dict[str, int]] = {}
    for idx, mot in enumerate(sorted(ensemble_mots)):
        vocab[mot] = {
            "id": idx,
            "total_occurrences": 0,
            "nb_documents": 0,
        }
    return vocab


def construire_mat_tf(corpus: Corpus, vocab: dict[str, dict[str, int]]) -> csr_matrix:
    """Construit la matrice creuse Documents x Mots contenant les Term Frequencies (TD 7 - 1.2)."""
    doc_ids = sorted(corpus.id2doc.keys())
    n_docs = len(doc_ids)
    n_mots = len(vocab)

    rows: list[int] = []
    cols: list[int] = []
    data: list[int] = []

    for i, doc_id in enumerate(doc_ids):
        doc = corpus.id2doc[doc_id]
        mots = Corpus.nettoyer_texte(doc.texte).split()
        compteur = Counter(mots)
        for mot, nb_occ in compteur.items():
            if mot in vocab:
                rows.append(i)
                cols.append(vocab[mot]["id"])
                data.append(nb_occ)

    mat_TF = csr_matrix((data, (rows, cols)), shape=(n_docs, n_mots), dtype=np.int64)
    return mat_TF


def completer_vocab(vocab: dict[str, dict[str, int]], mat_TF: csr_matrix) -> dict[str, dict[str, int]]:
    """Calcule depuis mat_TF le nombre total d'occurrences et de documents par mot et les stocke dans vocab (TD 7 - 1.3)."""
    total_occ = np.asarray(mat_TF.sum(axis=0)).ravel()
    doc_freq = np.asarray((mat_TF > 0).sum(axis=0)).ravel()

    for infos in vocab.values():
        j = infos["id"]
        infos["total_occurrences"] = int(total_occ[j])
        infos["nb_documents"] = int(doc_freq[j])

    return vocab


def construire_mat_tfidf(mat_TF: csr_matrix, vocab: dict[str, dict[str, int]]) -> csr_matrix:
    """Calcule la matrice creuse mat_TFxIDF à partir de mat_TF et vocab (TD 7 - 1.4).

    Utilise la formule TF-IDF classique (https://fr.wikipedia.org/wiki/TF-IDF) :
    - TF(i, j) = mat_TF[i, j] / sum_k mat_TF[i, k]
    - IDF(j)   = log(N / df_j)
    - TFxIDF(i, j) = TF(i, j) * IDF(j)
    """
    n_docs, n_mots = mat_TF.shape
    if n_docs == 0 or n_mots == 0:
        return csr_matrix((n_docs, n_mots), dtype=np.float64)

    # Normalisation des lignes (TF relatif par document)
    longueurs_docs = np.asarray(mat_TF.sum(axis=1)).ravel().astype(np.float64)
    inv_longueurs = np.where(longueurs_docs > 0, 1.0 / longueurs_docs, 0.0)

    # Calcul du vecteur IDF depuis les fréquences documentaires stockées dans vocab
    df = np.zeros(n_mots, dtype=np.float64)
    for infos in vocab.values():
        df[infos["id"]] = infos["nb_documents"]
    idf = np.where(df > 0, np.log(n_docs / df), 0.0)

    # Produit creux : diag(1 / len_doc) @ mat_TF @ diag(idf)
    mat_TFxIDF = (diags(inv_longueurs) @ mat_TF.astype(np.float64) @ diags(idf)).tocsr()
    mat_TFxIDF.eliminate_zeros()
    return mat_TFxIDF


def vectoriser_requete(requete: str, vocab: dict[str, dict[str, int]]) -> np.ndarray:
    """Transforme une requête utilisateur en vecteur sur le vocabulaire (TD 7 - Partie 2)."""
    vec_requete = np.zeros(len(vocab), dtype=np.float64)
    mots = Corpus.nettoyer_texte(requete).split()
    for mot in mots:
        if mot in vocab:
            vec_requete[vocab[mot]["id"]] += 1.0
    return vec_requete


def calculer_similarite_cosinus(mat: csr_matrix, vec_requete: np.ndarray) -> np.ndarray:
    """Calcule la similarité cosinus entre le vecteur requête et chaque document de la matrice (TD 7 - Partie 2)."""
    n_docs = mat.shape[0]
    norme_requete = float(np.linalg.norm(vec_requete))
    if n_docs == 0 or norme_requete == 0.0:
        return np.zeros(n_docs, dtype=np.float64)

    produits_scalaires = np.asarray(mat.dot(vec_requete), dtype=np.float64).ravel()
    normes_docs = np.sqrt(np.asarray(mat.multiply(mat).sum(axis=1), dtype=np.float64).ravel())
    denominateurs = normes_docs * norme_requete

    return np.divide(produits_scalaires,denominateurs, out=np.zeros(n_docs, dtype=np.float64), where=denominateurs > 0)


def rechercher_documents(corpus: Corpus,vocab: dict[str, dict[str, int]],mat: csr_matrix,requete: str,n_resultats: int = 5) -> list[tuple[int, float, Document]]:
    """Recherche les meilleurs documents correspondant aux mots-clefs via la similarité cosinus (TD 7 - Partie 2)."""
    vec_requete = vectoriser_requete(requete, vocab)
    scores = calculer_similarite_cosinus(mat, vec_requete)

    doc_ids = sorted(corpus.id2doc.keys())
    indices_tries = np.argsort(scores)[::-1]

    resultats: list[tuple[int, float, Document]] = []
    for idx in indices_tries:
        score = float(scores[idx])
        if score <= 0.0 or len(resultats) >= n_resultats:
            break
        doc_id = doc_ids[int(idx)]
        resultats.append((doc_id, score, corpus.id2doc[doc_id]))

    return resultats


def main() -> None:
    corpus = Corpus(nom="Corpus Climat")
    if is_csv_populated(CORPUS_FILE):
        logger.info("Fichier CSV existant et rempli détecté (%s)", CORPUS_FILE)
        corpus.load(CORPUS_FILE)
        corpus.save(CORPUS_FILE)
        id2doc = corpus.id2doc
        id2aut = corpus.authors
        print(f"Corpus chargé depuis '{CORPUS_FILE}' : {corpus.ndoc} documents, {corpus.naut} auteurs.")
    else:
        logger.info("Fichier CSV absent ou vide. Récupération des documents via les API...")
        hn_docs = fetch_hacker_news_documents(query="climate", hits_per_page=50)
        arxiv_docs = fetch_arxiv_documents(search_query="all:climate", start=0, max_results=5)

        all_docs = hn_docs + arxiv_docs
        print(f"Total instances Document créées via API : {len(all_docs)}")
        print(f"  - Hacker News : {len(hn_docs)}")
        print(f"  - arXiv       : {len(arxiv_docs)}")

        for doc in all_docs:
            corpus.add(doc)

        id2doc = corpus.id2doc
        id2aut = corpus.authors
        corpus.save(CORPUS_FILE)
        print(f"Corpus sauvegardé dans '{CORPUS_FILE}' (séparateur ';').")

    if id2doc:
        premier_id = next(iter(id2doc))
        premier_doc = id2doc[premier_id]
        print(f"Affichage digeste via print(doc) (__str__) : {premier_doc}")
        print("\nAffichage complet via doc.afficher() :")
        premier_doc.afficher()

    print(f"Nombre d'auteurs dans id2aut : {len(id2aut)}")
    if id2aut:
        auteur_exemple = max(id2aut.values(), key=lambda a: a.ndoc)
        print(f"Exemple d'auteur (__str__) : {auteur_exemple}")
        afficher_stats_auteur(id2aut, auteur_exemple.name)
        try:
            choix_auteur = input("\nEntrez le nom d'un auteur pour voir ses statistiques (ou Entrée pour passer) : ").strip()
            if choix_auteur:
                afficher_stats_auteur(id2aut, choix_auteur)
        except EOFError:
            pass

    print(f"Représentation du corpus (__repr__) : {corpus!r}")
    print()
    corpus.afficher_par_date(n=5)
    print()
    corpus.afficher_par_titre(n=5)

    mot_recherche = "climate"
    passages = corpus.search(mot_recherche)
    print(f"{len(passages)} passage(s) trouvé(s) (affichage des 5 premiers) :")
    for i, passage in enumerate(passages[:5], 1):
        print(f"  {i}. ...{passage}...")

    df_concorde = corpus.concorde(mot_recherche, taille_contexte=25)
    print(df_concorde.head(10).to_string(index=False))

    exemple_html = 'Voici un <a href="https://example.com" rel="nofollow">lien</a> et du <i>texte en italique</i>.'
    print(f"  Avant : {exemple_html}")
    print(f"  Après : {Corpus.supprimer_balises(exemple_html)}")

    exemple_sale = 'Hello World! <p>Some HTML</p>\nLine2... 42 tests & résultats.'
    print(f"  Avant : {exemple_sale!r}")
    print(f"  Après : {Corpus.nettoyer_texte(exemple_sale)!r}")

    corpus.stats(n=10)

    vocab = construire_vocab(corpus)
    print(f"Nombre de mots uniques dans vocab : {len(vocab)}")
    print("Aperçu des 5 premiers mots (ordre alphabétique) :")
    for mot in list(vocab.keys())[:5]:
        print(f"  '{mot}' -> {vocab[mot]}")

    mat_TF = construire_mat_tf(corpus, vocab)
    total_cases = mat_TF.shape[0] * mat_TF.shape[1]
    taux_creux = (1.0 - mat_TF.nnz / total_cases) * 100 if total_cases > 0 else 0.0
    print(f"Type       : {type(mat_TF).__name__}")
    print(f"Dimensions : {mat_TF.shape[0]} documents x {mat_TF.shape[1]} mots")
    print(f"Valeurs non nulles : {mat_TF.nnz} (matrice creuse à {taux_creux:.2f}%)")

    completer_vocab(vocab, mat_TF)
    top_mots = sorted(vocab.items(), key=lambda item: item[1]["total_occurrences"], reverse=True)[:10]
    print("Les 10 mots les plus fréquents (calculés depuis mat_TF) :")
    for mot, infos in top_mots:
        print(
            f"  '{mot}' -> id={infos['id']}, "
            f"total_occurrences={infos['total_occurrences']}, "
            f"nb_documents={infos['nb_documents']}"
        )

    mat_TFxIDF = construire_mat_tfidf(mat_TF, vocab)
    print(f"Type       : {type(mat_TFxIDF).__name__}")
    print(f"Dimensions : {mat_TFxIDF.shape[0]} documents x {mat_TFxIDF.shape[1]} mots")
    print(f"Valeurs non nulles : {mat_TFxIDF.nnz}")

    if mat_TFxIDF.shape[0] > 0:
        id2mot = {infos["id"]: mot for mot, infos in vocab.items()}
        premier_doc_id = sorted(corpus.id2doc.keys())[0]
        ligne0 = mat_TFxIDF.getrow(0)
        paires = sorted(zip(ligne0.indices, ligne0.data), key=lambda x: x[1], reverse=True)[:5]
        print(f"Top 5 mots par score TF-IDF dans le document {premier_doc_id} ('{corpus.id2doc[premier_doc_id].titre}') :")
        for col_idx, score in paires:
            print(f"  '{id2mot[col_idx]}' : {score:.4f}")

    requete_defaut = "climate change report"
    try:
        requete_utilisateur = input(
            f"Entrez quelques mots-clefs pour la recherche (Entrée pour '{requete_defaut}') : "
        ).strip()
    except EOFError:
        requete_utilisateur = ""

    requete = requete_utilisateur or requete_defaut
    mots_requete = Corpus.nettoyer_texte(requete).split()
    mots_connus = [m for m in mots_requete if m in vocab]
    mots_inconnus = [m for m in mots_requete if m not in vocab]
    print(f"Requête : '{requete}' (mots reconnus : {mots_connus}" + (f", ignorés : {mots_inconnus})" if mots_inconnus else ")"))

    resultats = rechercher_documents(corpus, vocab, mat_TFxIDF, requete, n_resultats=5)
    if not resultats:
        print("Aucun document ne correspond à cette requête.")
    else:
        print(f"Meilleurs résultats ({len(resultats)} document(s)) :")
        for rang, (doc_id, score, doc) in enumerate(resultats, 1):
            source_str = f" [{doc.getType()}]" if doc.getType() else ""
            print(f"  {rang}. (score={score:.4f}) [id={doc_id}]{source_str} {doc.titre} — Auteur : {doc.auteur}")

    print("\n--- TD 7 (Partie 3) : Test de la classe SearchEngine ---")
    moteur = SearchEngine(corpus)
    df_resultats = moteur.search(requete, n_resultats=5)
    print(df_resultats[["id", "score", "titre", "auteur"]].to_string(index=False))


if __name__ == "__main__":
    main()
