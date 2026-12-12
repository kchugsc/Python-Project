from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
from tqdm import tqdm
from Corpus import Corpus


class SearchEngine:
    """Moteur de recherche basé sur la matrice Documents x Termes (TD 7 - Partie 3)."""

    def __init__(self, corpus: Corpus):
        self.corpus = corpus
        self.vocab: dict[str, dict[str, int]] = self._construire_vocab()
        self.mat_TF: csr_matrix = self._construire_mat_tf()
        self._completer_vocab()
        self.mat_TFxIDF: csr_matrix = self._construire_mat_tfidf()

    def _construire_vocab(self) -> dict[str, dict[str, int]]:
        """Construit le dictionnaire vocab trié par ordre alphabétique."""
        ensemble_mots: set[str] = set()
        for doc in self.corpus.id2doc.values():
            mots = Corpus.nettoyer_texte(doc.texte).split()
            ensemble_mots.update(mots)

        return {
            mot: {"id": idx, "total_occurrences": 0, "nb_documents": 0}
            for idx, mot in enumerate(sorted(ensemble_mots))
        }

    def _construire_mat_tf(self) -> csr_matrix:
        """Construit la matrice creuse Documents x Termes (TF)."""
        doc_ids = sorted(self.corpus.id2doc.keys())
        n_docs = len(doc_ids)
        n_mots = len(self.vocab)

        if n_docs == 0 or n_mots == 0:
            return csr_matrix((n_docs, n_mots), dtype=np.int64)

        rows: list[int] = []
        cols: list[int] = []
        data: list[int] = []

        for row_idx, doc_id in enumerate(
            tqdm(doc_ids, desc="Construction matrice Documents x Termes")
        ):
            mots = Corpus.nettoyer_texte(self.corpus.id2doc[doc_id].texte).split()
            comptes: dict[int, int] = {}
            for mot in mots:
                if mot in self.vocab:
                    col_idx = self.vocab[mot]["id"]
                    comptes[col_idx] = comptes.get(col_idx, 0) + 1
            for col_idx, count in comptes.items():
                rows.append(row_idx)
                cols.append(col_idx)
                data.append(count)

        return csr_matrix((data, (rows, cols)), shape=(n_docs, n_mots), dtype=np.int64)

    def _completer_vocab(self) -> None:
        """Calcule total_occurrences et nb_documents depuis mat_TF et les stocke dans vocab."""
        if self.mat_TF.shape[1] == 0:
            return
        total_occ = np.asarray(self.mat_TF.sum(axis=0)).ravel()
        nb_docs = np.asarray((self.mat_TF > 0).sum(axis=0)).ravel()

        for infos in self.vocab.values():
            col_idx = infos["id"]
            infos["total_occurrences"] = int(total_occ[col_idx])
            infos["nb_documents"] = int(nb_docs[col_idx])

    def _construire_mat_tfidf(self) -> csr_matrix:
        """Calcule la matrice TF-IDF à partir de mat_TF et vocab."""
        n_docs, n_mots = self.mat_TF.shape
        if n_docs == 0 or n_mots == 0:
            return csr_matrix((n_docs, n_mots), dtype=np.float64)

        longueurs = np.asarray(self.mat_TF.sum(axis=1), dtype=np.float64).ravel()
        inv_longueurs = np.divide(
            1.0, longueurs, out=np.zeros_like(longueurs), where=longueurs > 0
        )

        df = np.zeros(n_mots, dtype=np.float64)
        for infos in self.vocab.values():
            df[infos["id"]] = infos["nb_documents"]
        idf = np.zeros(n_mots, dtype=np.float64)
        mask_df = df > 0
        idf[mask_df] = np.log(n_docs / df[mask_df])

        mat_tfidf = (diags(inv_longueurs) @ self.mat_TF.astype(np.float64) @ diags(idf)).tocsr()
        mat_tfidf.eliminate_zeros()
        return mat_tfidf

    def _vectoriser_requete(self, requete: str) -> np.ndarray:
        """Transforme une requête utilisateur en vecteur sur le vocabulaire."""
        vec_requete = np.zeros(len(self.vocab), dtype=np.float64)
        mots = Corpus.nettoyer_texte(requete).split()
        for mot in mots:
            if mot in self.vocab:
                vec_requete[self.vocab[mot]["id"]] += 1.0
        return vec_requete

    def _calculer_similarite_cosinus(self, vec_requete: np.ndarray) -> np.ndarray:
        """Calcule la similarité cosinus entre le vecteur requête et chaque document."""
        n_docs = self.mat_TFxIDF.shape[0]
        norme_requete = float(np.linalg.norm(vec_requete))
        if n_docs == 0 or norme_requete == 0.0:
            return np.zeros(n_docs, dtype=np.float64)

        produits_scalaires = np.asarray(self.mat_TFxIDF.dot(vec_requete), dtype=np.float64).ravel()
        normes_docs = np.sqrt(np.asarray(self.mat_TFxIDF.multiply(self.mat_TFxIDF).sum(axis=1), dtype=np.float64).ravel())
        denominateurs = normes_docs * norme_requete

        return np.divide(produits_scalaires, denominateurs, out=np.zeros(n_docs, dtype=np.float64), where=denominateurs > 0)

    def search(self, requete: str, n_resultats: int = 5) -> pd.DataFrame:
        """Recherche les n_resultats meilleurs documents et retourne un DataFrame pandas (TD 7 - Partie 3)."""
        colonnes = ["id", "score", "titre", "auteur", "date", "origine", "url", "texte"]
        if not requete or n_resultats <= 0:
            return pd.DataFrame(columns=colonnes)

        vec_requete = self._vectoriser_requete(requete)
        scores = self._calculer_similarite_cosinus(vec_requete)

        doc_ids = sorted(self.corpus.id2doc.keys())
        indices_tries = np.argsort(scores)[::-1]

        lignes = []
        for idx in indices_tries:
            score = float(scores[idx])
            if score <= 0.0 or len(lignes) >= n_resultats:
                break
            doc_id = doc_ids[int(idx)]
            doc = self.corpus.id2doc[doc_id]
            lignes.append({
                "id": doc_id,
                "score": round(score, 4),
                "titre": doc.titre,
                "auteur": doc.auteur,
                "date": doc.date.strftime("%Y-%m-%d") if hasattr(doc.date, "strftime") else str(doc.date),
                "origine": doc.getType(),
                "url": doc.url,
                "texte": doc.texte,
            })

        return pd.DataFrame(lignes, columns=colonnes)
