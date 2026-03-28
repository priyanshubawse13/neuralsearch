import React, { useState } from "react";
import SearchBar from "./components/SearchBar";
import ResultCard from "./components/ResultCard";
import UploadPanel from "./components/UploadPanel";

const API = "http://localhost:8000/api";

export default function App() {
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleSearch = async (question, topK) => {
    setLoading(true);
    setError("");
    try {
      const res = await fetch(`${API}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, top_k: topK }),
      });
      if (!res.ok) throw new Error(`Server error: ${res.status}`);
      const data = await res.json();
      setResults(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ maxWidth: 800, margin: "0 auto", padding: 24, fontFamily: "system-ui" }}>
      <h1 style={{ fontSize: 28, fontWeight: 700, marginBottom: 8 }}>NeuralSearch</h1>
      <p style={{ color: "#666", marginBottom: 24 }}>
        RAG-powered semantic search. Upload documents, ask questions.
      </p>
      <UploadPanel apiBase={API} />
      <SearchBar onSearch={handleSearch} loading={loading} />
      {error && <p style={{ color: "red", marginTop: 12 }}>{error}</p>}
      {results && (
        <div style={{ marginTop: 24 }}>
          <div style={{
            background: "#f0f7ff", borderRadius: 8, padding: 16, marginBottom: 16
          }}>
            <h3 style={{ margin: "0 0 8px", fontWeight: 600 }}>Answer</h3>
            <p style={{ margin: 0, lineHeight: 1.6 }}>{results.answer}</p>
          </div>
          <h3 style={{ fontWeight: 600, marginBottom: 8 }}>
            Sources ({results.sources.length})
          </h3>
          {results.sources.map((src, i) => (
            <ResultCard key={i} source={src} index={i + 1} />
          ))}
        </div>
      )}
    </div>
  );
}
