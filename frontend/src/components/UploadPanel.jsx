import React, { useState } from "react";

export default function UploadPanel({ apiBase }) {
  const [uploading, setUploading] = useState(false);
  const [message, setMessage] = useState("");

  const handleUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setUploading(true);
    setMessage("");
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(`${apiBase}/ingest`, {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Upload failed");
      }
      const data = await res.json();
      setMessage(
        `Ingested "${data.filename}" into ${data.chunks_created} chunks.`
      );
    } catch (err) {
      setMessage(`Error: ${err.message}`);
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  };

  return (
    <div style={{
      border: "2px dashed #cbd5e1", borderRadius: 8,
      padding: 16, marginBottom: 20, textAlign: "center",
    }}>
      <label style={{ cursor: "pointer", fontWeight: 500, color: "#2563eb" }}>
        {uploading ? "Uploading..." : "Upload Document (PDF, TXT, MD)"}
        <input
          type="file"
          accept=".pdf,.txt,.md"
          onChange={handleUpload}
          disabled={uploading}
          style={{ display: "none" }}
        />
      </label>
      {message && (
        <p style={{ marginTop: 8, fontSize: 13, color: "#374151" }}>{message}</p>
      )}
    </div>
  );
}
