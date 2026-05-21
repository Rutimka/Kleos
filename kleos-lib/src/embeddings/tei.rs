// ============================================================================
// TEI EMBEDDING PROVIDER -- Hugging Face Text Embeddings Inference
//
// Configured via:
//   ENGRAM_EMBEDDING_URL  -- TEI base URL (e.g. http://tei:8080)
//   ENGRAM_EMBEDDING_DIM  -- expected vector dimension (default: 1024)
//   LLM_API_KEY           -- optional Bearer token
// ============================================================================

use crate::embeddings::EmbeddingProvider;
use crate::{EngError, Result};
use tracing::Instrument;

pub struct TeiProvider {
    http: reqwest::Client,
    embed_url: String,
    dim: usize,
    auth_header: Option<String>,
}

impl TeiProvider {
    pub fn new(base_url: &str, dim: usize, api_key: Option<&str>) -> Self {
        let embed_url = format!("{}/embed", base_url.trim_end_matches('/'));
        let auth_header = api_key
            .filter(|k| !k.is_empty())
            .map(|k| format!("Bearer {}", k));
        Self {
            http: reqwest::Client::new(),
            embed_url,
            dim,
            auth_header,
        }
    }
}

impl EmbeddingProvider for TeiProvider {
    fn embed<'a>(
        &'a self,
        text: &'a str,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Vec<f32>>> + Send + 'a>> {
        let span = tracing::info_span!("embed_tei", backend = "tei", text_len = text.len());
        Box::pin(
            async move {
                let mut req = self
                    .http
                    .post(&self.embed_url)
                    .json(&serde_json::json!({ "inputs": text }));

                if let Some(ref auth) = self.auth_header {
                    req = req.header("Authorization", auth.as_str());
                }

                let resp = req.send().await.map_err(|e| {
                    EngError::Internal(format!("tei embed network: {}", e))
                })?;

                if !resp.status().is_success() {
                    return Err(EngError::Internal(format!(
                        "tei embed returned {}",
                        resp.status()
                    )));
                }

                // TEI returns [[f32, ...]] — one embedding per input
                let body: Vec<Vec<f32>> = resp.json().await.map_err(|e| {
                    EngError::Internal(format!("tei embed parse: {}", e))
                })?;

                let embedding = body
                    .into_iter()
                    .next()
                    .ok_or_else(|| EngError::Internal("tei embed: empty response".into()))?;

                if embedding.len() != self.dim {
                    return Err(EngError::Internal(format!(
                        "tei embed dimension mismatch: expected {}, got {}",
                        self.dim,
                        embedding.len()
                    )));
                }

                Ok(embedding)
            }
            .instrument(span),
        )
    }

    fn embed_batch<'a>(
        &'a self,
        texts: &'a [String],
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Vec<Vec<f32>>>> + Send + 'a>>
    {
        let span = tracing::info_span!("embed_batch_tei", backend = "tei", count = texts.len());
        Box::pin(
            async move {
                if texts.is_empty() {
                    return Ok(vec![]);
                }

                let mut req = self
                    .http
                    .post(&self.embed_url)
                    .json(&serde_json::json!({ "inputs": texts }));

                if let Some(ref auth) = self.auth_header {
                    req = req.header("Authorization", auth.as_str());
                }

                let resp = req.send().await.map_err(|e| {
                    EngError::Internal(format!("tei embed_batch network: {}", e))
                })?;

                if !resp.status().is_success() {
                    return Err(EngError::Internal(format!(
                        "tei embed_batch returned {}",
                        resp.status()
                    )));
                }

                let embeddings: Vec<Vec<f32>> = resp.json().await.map_err(|e| {
                    EngError::Internal(format!("tei embed_batch parse: {}", e))
                })?;

                if embeddings.len() != texts.len() {
                    return Err(EngError::Internal(format!(
                        "tei embed_batch count mismatch: expected {}, got {}",
                        texts.len(),
                        embeddings.len()
                    )));
                }

                for (i, emb) in embeddings.iter().enumerate() {
                    if emb.len() != self.dim {
                        return Err(EngError::Internal(format!(
                            "tei embed_batch[{}] dimension mismatch: expected {}, got {}",
                            i, self.dim, emb.len()
                        )));
                    }
                }

                Ok(embeddings)
            }
            .instrument(span),
        )
    }
}
