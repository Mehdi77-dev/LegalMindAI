import { FormEvent, useState } from "react";

type Source = {
  article_id?: string | null;
  article_number?: string | null;
  document_id?: string | null;
  document_title?: string | null;
  chunk_id?: string | null;
  text?: string | null;
  pages?: Array<number | string>;
  url?: string | null;
};
type Answer = {
  request_id: string;
  status: string;
  answer: string;
  display_kind?: string | null;
  publication_allowed: boolean;
  legal_answer_allowed: boolean;
  sources: Source[];
};

const API = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";
function safeSourceUrl(value?: string | null): string | null {
  if (!value) return null;
  try {
    const url = new URL(value);
    return url.protocol === "http:" || url.protocol === "https:" ? url.toString() : null;
  } catch { return null; }
}

export default function App() {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function submit(event?: FormEvent) {
    event?.preventDefault();
    setError("");
    setAnswer(null);
    setLoading(true);
    try {
      const response = await fetch(`${API}/api/qa`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        const detail = data?.detail;
        throw new Error(typeof detail?.message === "string" ? detail.message :
          detail?.code === "inference_unavailable"
            ? "L’inférence n’est pas disponible. Vérifiez la connexion au serveur autorisé."
            : `La requête a échoué (HTTP ${response.status}).`);
      }
      setAnswer(data as Answer);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Erreur de connexion au service.");
    } finally {
      setLoading(false);
    }
  }

  return <main className="shell">
    <header className="topbar">
      <a className="brand" href="#top" aria-label="LegalMind AI accueil">
        <span className="brand-mark">L</span><span>LegalMind <em>AI</em></span>
      </a>
      <span className="top-note">Assistant documentaire · Droit marocain</span>
    </header>
    <section className="hero" id="top">
      <div className="eyebrow"><span className="pulse" /> INFORMATION JURIDIQUE DOCUMENTAIRE</div>
      <h1>Comprendre les textes,<br /><span>avec leurs sources.</span></h1>
      <p className="intro">Posez une question sur le droit du travail ou les obligations et contrats. LegalMind recherche les passages du corpus et affiche les sources disponibles.</p>
      <form onSubmit={submit} className="ask-card">
        <label htmlFor="question">Votre question</label>
        <textarea id="question" value={question} onChange={e => setQuestion(e.target.value)} maxLength={2000} rows={4} placeholder="Ex. Quelles conditions le Code prévoit-il pour…" />
        <div className="ask-footer"><span>{question.length}/2000</span><button disabled={loading || !question.trim()}>{loading ? <><span className="spinner" /> Recherche et génération…</> : <>Poser la question <span aria-hidden="true">→</span></>}</button></div>
      </form>
      {loading && <div className="status-line" role="status">Recherche des sources et préparation de la réponse…</div>}
      {error && <section className="result error" role="alert"><div className="result-label">SERVICE INDISPONIBLE</div><p>{error}</p><button className="retry" onClick={() => submit()}>Réessayer</button></section>}
      {answer && <section className={`result ${answer.legal_answer_allowed ? "" : "abstention"}`} aria-live="polite">
        <div className="result-label">{answer.legal_answer_allowed ? "RÉPONSE DOCUMENTAIRE" : "ABSTENTION / LIMITE"}</div>
        <p className="answer-text">{answer.answer}</p>
        {answer.sources.length > 0 && <div className="sources"><h2>Sources consultées</h2>{answer.sources.map((source, index) => <article className="source" key={source.chunk_id ?? source.article_id ?? index}>
          <div className="source-head"><strong>{source.document_title ?? source.document_id ?? "Document juridique"}</strong>{source.article_number && <span>Article {source.article_number}</span>}</div>
        {source.text && <p>{source.text}</p>}
          <div className="source-meta">{source.pages?.length ? `Page(s) ${source.pages.join(", ")}` : null}{safeSourceUrl(source.url) && <a href={safeSourceUrl(source.url)!} target="_blank" rel="noreferrer">Ouvrir la source officielle ↗</a>}</div>
        </article>)}</div>}
        <small className="request-ref">Référence de requête : {answer.request_id}</small>
      </section>}
    </section>
    <footer className="disclaimer"><span className="info-icon">i</span><p><strong>Information, pas conseil juridique.</strong> Le corpus couvre actuellement le droit du travail et les obligations et contrats. Certains textes, dont le droit de la consommation, sont hors périmètre. Les versions documentaires peuvent ne pas refléter les dernières évolutions légales. Faites vérifier toute situation par un professionnel du droit.</p></footer>
    <div className="footer-line">PROJET ACADÉMIQUE EMSI MARRAKECH <span>·</span> SOURCES ET LIMITES AFFICHÉES</div>
  </main>;
}
