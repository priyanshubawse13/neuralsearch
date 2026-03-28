import React from "react";

export default function ResultCard({ source, index }) {
  const score = (source.relevance_score * 100).toFixed(1);
  return (
    <div style={{
      border: "1px solid #e2e8f0", borderRadius: 8,
      padding: 14, marginBottom: 10, background: "#fff",
    }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
        <span style={{ fontWeight: 600, fontSize: 13 }}>
          Source {index}: {source.metadata?.filename || "Unknown"}
        </span>
        <span style={{
          background: score > 80 ? "#dcfce7" : "#fef9c3",
          padding: "2px 8px", borderRadius: 12, fontSize: 12, fontWeight: 600,
        }}>
          {score}% match
        </span>
      </div>
      <p style={{ margin: 0, fontSize: 14, color: "#374151", lineHeight: 1.5 }}>
        {source.text.length > 300 ? source.text.slice(0, 300) + "..." : source.text}
      </p>
    </div>
  );
}
