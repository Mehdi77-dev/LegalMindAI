"""Build a standalone HTML review from original PDF pages; no model inference."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
VERSION = ROOT / "data" / "versions" / "legal_articles_v1.1.0_candidate"
OUTPUT = ROOT / "reports" / "retrieval" / "visual_review_5f1bis.html"


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def main() -> Path:
    old = {r["article_id"]: r for r in rows(ROOT / "data/processed/legal_articles.jsonl")}
    new = {r["article_id"]: r for r in rows(VERSION / "legal_articles.jsonl")}
    notes = {r["note_id"]: r for r in rows(VERSION / "editorial_notes.jsonl")}
    changes = rows(VERSION / "change_log.jsonl")
    uncertain = rows(VERSION / "unmatched_candidate_blocks.jsonl")
    top = sorted(changes, key=lambda r: (r["old_chars"] - r["new_chars"]) / max(r["old_chars"], 1), reverse=True)[:12]
    extra_ids = [
        "LAB_LAW_65_99_ART_0024", "LAB_LAW_65_99_ART_0043", "LAB_LAW_65_99_ART_0395",
        "OBL_DOC_1913_ART_0002", "OBL_DOC_1913_ART_0085", "OBL_DOC_1913_ART_0269",
        "OBL_DOC_1913_ART_0319", "OBL_DOC_1913_ART_0549", "OBL_DOC_1913_ART_0553",
        "OBL_DOC_1913_ART_0635", "OBL_DOC_1913_ART_0723",
    ]
    explanations = {
        "LAB_LAW_65_99_ART_0395": "Vérifier que le fragment retranché appartient au titre suivant et que la prescription de deux ans est complète.",
        "OBL_DOC_1913_ART_0002": "Conserver « cause liste » en attente d'une lecture visuelle du mot imprimé ; aucune substitution automatique.",
        "OBL_DOC_1913_ART_0085": "Confirmer que la concurrence déloyale est une citation éditoriale externe et que le corps sur la responsabilité continue page suivante.",
        "OBL_DOC_1913_ART_0269": "Confirmer que le bloc sur le bien repris est une note étrangère et que « incendies, sauterelles » est continu.",
        "OBL_DOC_1913_ART_0549": "Confirmer que la citation de la loi 31-08 est une note externe et que les exceptions à la garantie restent dans le corps.",
        "OBL_DOC_1913_ART_0553": "Distinguer le délai de notification de sept jours de la prescription d'action citée en note.",
        "OBL_DOC_1913_ART_0635": "Contrôler le titre « choie louée » ; il a été séparé du corps sans correction du mot imprimé.",
        "OBL_DOC_1913_ART_0723": "Confirmer que les renvois au Code du travail sont des notes et que les définitions de louage restent complètes.",
    }
    pdfs: dict[str, fitz.Document] = {}
    images: dict[tuple[str, int], str] = {}

    def page_image(document_id: str, source_path: str, page: int) -> str:
        key = (document_id, page)
        if key not in images:
            doc = pdfs.get(document_id)
            if doc is None:
                doc = fitz.open(ROOT / source_path)
                pdfs[document_id] = doc
            if not 1 <= page <= doc.page_count:
                raise ValueError(f"Page invalide : {document_id} p. {page}")
            pix = doc.load_page(page - 1).get_pixmap(dpi=110, alpha=False)
            images[key] = base64.b64encode(pix.tobytes("png")).decode("ascii")
        return f'<figure><img loading="lazy" src="data:image/png;base64,{images[key]}" alt="{esc(document_id)} p. {page}"><figcaption>{esc(document_id)} — page {page}</figcaption></figure>'

    parts = ["""<!doctype html><html lang="fr"><meta charset="utf-8"><title>LegalMind — revue visuelle 5F.1 bis</title>
<style>body{font:16px/1.5 system-ui;max-width:1120px;margin:2rem auto;padding:0 1rem;color:#17202a}h1,h2{color:#17365d}.case{border:1px solid #c8d2dc;border-radius:8px;padding:1rem;margin:1.4rem 0;break-inside:avoid}.grid{display:grid;grid-template-columns:1fr 1fr;gap:1rem}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f5f7;padding:.8rem;border-radius:5px}figure{display:inline-block;max-width:48%;margin:.4rem}img{width:100%;border:1px solid #ccc}figcaption{font-size:.85rem}.note{background:#fff4d6}.decision{background:#e8f1ff;padding:.7rem}@media print{figure{max-width:48%}.case{break-inside:avoid}}</style>
<h1>Revue visuelle du corpus v1.1.0-candidate</h1><p>Captures des PDF originaux. Aucun cas n'est validé automatiquement. Comparer le texte principal, les notes et la page imprimée avant de décider.</p>"""]

    def article_case(aid: str, category: str) -> None:
        before, after = old[aid], new[aid]
        note_rows = [notes[nid] for nid in after.get("editorial_note_ids", [])]
        pages = set(range(before["page_start"], before["page_end"] + 1))
        pages.update(n["page_number"] for n in note_rows)
        reason = explanations.get(aid, "Confirmer que les blocs retirés sont éditoriaux et que toute règle, condition, exception, négation et montant restent dans le corps.")
        proposed = "Conserver le candidat si la comparaison visuelle confirme la séparation ; sinon laisser le cas en attente et documenter la correction précise."
        if aid == "OBL_DOC_1913_ART_0002":
            proposed = "Maintenir le texte inchangé jusqu'à preuve visuelle du mot imprimé ; ne corriger qu'avec une référence à la page PDF."
        parts.append(f'<section class="case"><h2>{esc(aid)} — {esc(category)}</h2><p>Document : {esc(before["document_id"])} ; pages : {before["page_start"]}–{before["page_end"]}. Réduction : {len(before["cleaned_article_text"])} → {len(after["cleaned_article_text"])} caractères.</p>')
        parts.append(f'<p><strong>Motif de revue :</strong> {esc(reason)}</p><div class="grid"><div><h3>Avant</h3><pre>{esc(before["cleaned_article_text"])}</pre></div><div><h3>Après, texte principal candidat</h3><pre>{esc(after["cleaned_article_text"])}</pre></div></div>')
        parts.append('<h3>Texte éditorial séparé</h3>')
        if note_rows:
            for note in note_rows:
                parts.append(f'<div class="note"><p>{esc(note["note_id"])} — p. {note["page_number"]}, bloc {note["block_index"]}, polices {esc(note["fonts"])}</p><pre>{esc(note["text"])}</pre></div>')
        else:
            parts.append('<p>Aucun bloc éditorial associé à cet article.</p>')
        for title in after.get("removed_trailing_titles", []):
            parts.append(f'<p><strong>Titre retiré du corps :</strong> {esc(title)}</p>')
        parts.append('<h3>Pages PDF originales</h3>')
        parts.extend(page_image(before["document_id"], before["source_relative_path"], page) for page in sorted(pages))
        parts.append(f'<p class="decision"><strong>Décision proposée :</strong> {esc(proposed)}<br>Décision humaine : ☐ approuver ☐ corriger ☐ laisser en attente. Motif / relecteur / date : ____________________</p></section>')

    parts.append("<h2>Douze plus fortes réductions</h2>")
    for item in top:
        article_case(item["article_id"], "réduction forte")
    parts.append("<h2>Anomalies complémentaires</h2>")
    top_ids = {item["article_id"] for item in top}
    for aid in extra_ids:
        if aid not in top_ids:
            article_case(aid, "anomalie documentée")
    parts.append("<h2>Cinq blocs incertains, conservés sans correction</h2>")
    source_by_doc = {r["document_id"]: r["source_relative_path"] for r in old.values()}
    for item in uncertain:
        parts.append(f'<section class="case"><h3>{esc(item["document_id"])} p. {item["page_number"]}, bloc {item["block_index"]}</h3><p>Texte avant/après : inchangé ou non attribué à un article éligible. Le bloc n’a pas été supprimé.</p><pre>{esc(item["text"])}</pre>')
        parts.append(page_image(item["document_id"], source_by_doc[item["document_id"]], item["page_number"]))
        parts.append('<p class="decision"><strong>Décision proposée :</strong> conserver sans attribution jusqu’à identification visuelle de sa fonction et de son article éventuel. Décision humaine : ☐ conserver ☐ attribuer avec preuve ☐ autre. Motif / relecteur / date : ____________________</p></section>')
    parts.append("</html>")
    OUTPUT.write_text("\n".join(parts), encoding="utf-8")
    for doc in pdfs.values():
        doc.close()
    return OUTPUT


if __name__ == "__main__":
    print(main())
