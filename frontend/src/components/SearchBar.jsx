import React, { useState } from "react";

export default function SearchBar({ onSearch, loading }) {
  const [question, setQuestion] = useState("");
  const [topK, setTopK] = useState(5);

  const handleSubmit = (e) => {
    e.preventDefault();
    if (question.trim()) onSearch(question.trim(), topK);
  };

  return (
    <div style={{ marginBottom: 16 }}>
      <div style={{ display: "flex", gap: 8 }}>
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && handleSubmit(e)}
          placeholder="Ask a question about your documents..."
          style={{
            flex: 1, padding: "10px 14px", borderRadius: 6,
            border: "1px solid #ccc", fontSize: 15,
          }}
        />
        <select
          value={topK}
          onChange={(e) => setTopK(Number(e.target.value))}
          style={{ padding: "10px", borderRadius: 6, border: "1px solid #ccc" }}
        >
          {[3, 5, 10].map((n) => (
            <option key={n} value={n}>Top {n}</option>
          ))}
        </select>
        <button
          onClick={handleSubmit}
          disabled={loading || !question.trim()}
          style={{
            padding: "10px 20px", borderRadius: 6, border: "none",
            background: loading ? "#999" : "#2563eb", color: "#fff",
            cursor: loading ? "wait" : "pointer", fontWeight: 600,
          }}
        >
          {loading ? "Searching..." : "Search"}
        </button>
      </div>
    </div>
  );
}
