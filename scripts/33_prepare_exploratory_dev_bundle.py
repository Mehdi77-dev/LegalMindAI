"""Build a dev-only Colab query bundle; definitive mode stays review-gated."""
from __future__ import annotations
import argparse, hashlib, json, zipfile
from pathlib import Path
import yaml

ROOT=Path(__file__).resolve().parents[1]

def sha(data: bytes)->str:return hashlib.sha256(data).hexdigest()

def build(mode: str, root: Path=ROOT)->Path:
    if mode not in {"exploratory_dev","definitive"}: raise ValueError("Unknown mode")
    decisions=yaml.safe_load((root/"data/evaluation/human_review_decisions.yaml").read_text(encoding="utf8"))["decisions"]
    if mode=="definitive" and any(x.get("decision")=="pending" for x in decisions.values()): raise ValueError("Human review pending")
    q=[json.loads(x) for x in (root/"data/evaluation/retrieval_questions.jsonl").read_text(encoding="utf8").splitlines() if x.strip()]
    q=[x for x in q if x["split"]=="dev"] if mode=="exploratory_dev" else q
    if mode=="exploratory_dev" and (len(q)!=36 or any(x["split"]!="dev" for x in q)): raise ValueError("Dev-only question set invalid")
    rev=yaml.safe_load((root/"configs/model_revisions.yaml").read_text(encoding="utf8"))
    emb=root/"artifacts/versions/embeddings_v1.1.0_candidate";idx=root/"artifacts/versions/indexes_v1.1.0_candidate"
    cm=json.loads((emb/"embedding_manifest.json").read_text(encoding="utf8"));im=json.loads((idx/"faiss_index_manifest.json").read_text(encoding="utf8"))
    if cm["chunk_count"]!=1999 or im["chunk_count"]!=1999 or cm["dataset_version"]!="1.1.0-candidate":raise ValueError("Candidate corpus artifacts invalid")
    payload={"questions.jsonl":("\n".join(json.dumps(x,ensure_ascii=False) for x in q)+"\n").encode(),"model_revisions.yaml":(root/"configs/model_revisions.yaml").read_bytes(),"canonical_chunks.jsonl":(emb/"canonical_chunks.jsonl").read_bytes(),"index_row_mapping.jsonl":(idx/"index_row_mapping.jsonl").read_bytes(),"faiss_index_manifest.json":(idx/"faiss_index_manifest.json").read_bytes()}
    for key in ("multilingual_e5_small","multilingual_e5_base","bge_m3"):payload[f"{key}.faiss"]=(idx/f"{key}.faiss").read_bytes()
    manifest={"mode":mode,"dataset_version":"1.1.0-candidate","embedding_version":"v1.1.0-candidate","question_count":len(q),"splits":{"dev":sum(x["split"]=="dev" for x in q),"test":sum(x["split"]=="test" for x in q)},"models":rev["model_revisions"]["models"],"files":{n:{"size_bytes":len(b),"sha256":sha(b)} for n,b in payload.items()}}
    out=root/"artifacts/colab"/("exploratory_dev_query_bundle.zip" if mode=="exploratory_dev" else "definitive_query_bundle.zip")
    if out.exists(): raise FileExistsError(out)
    with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as z:
        for n,b in payload.items():z.writestr(n,b)
        z.writestr("bundle_manifest.json",json.dumps(manifest,ensure_ascii=False,indent=2))
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=["exploratory_dev","definitive"],required=True);a=p.parse_args();print(build(a.mode))
