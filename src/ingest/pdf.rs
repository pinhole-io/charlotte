//! Bounded PDF-to-Markdown extraction using `pdf_oxide`.

use pdf_oxide::PdfDocument;
use pdf_oxide::converters::{ConversionOptions, ReadingOrderMode};

use crate::browser::url_policy::UrlPolicy;
use crate::error::CharlotteError;
use crate::ingest::safe_fetch::fetch_bounded;

/// Default maximum PDF payload size accepted for download or parsing (25 MiB).
pub const PDF_DEFAULT_MAX_BYTES: usize = 25 * 1024 * 1024;
/// Default maximum number of pages extracted from one PDF.
pub const PDF_DEFAULT_MAX_PAGES: usize = 60;
/// Default maximum Markdown character count returned from one PDF.
pub const PDF_DEFAULT_MAX_MARKDOWN_CHARS: usize = 64_000;

/// Limits applied when downloading or extracting Markdown from a PDF.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PdfExtractOptions {
    pub max_bytes: usize,
    pub max_pages: usize,
    pub max_markdown_chars: usize,
}

impl Default for PdfExtractOptions {
    fn default() -> Self {
        Self {
            max_bytes: PDF_DEFAULT_MAX_BYTES,
            max_pages: PDF_DEFAULT_MAX_PAGES,
            max_markdown_chars: PDF_DEFAULT_MAX_MARKDOWN_CHARS,
        }
    }
}

/// Extracted PDF content and truncation metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PdfMarkdown {
    pub markdown: String,
    pub pages_total: usize,
    pub pages_extracted: usize,
    pub truncated: bool,
    pub note: Option<String>,
}

/// Fetched remote PDF together with its extracted Markdown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchedPdf {
    pub final_url: String,
    pub status: u16,
    pub content_type: Option<String>,
    pub content: PdfMarkdown,
}

/// Return true when HTTP metadata or leading bytes identify a PDF payload.
#[must_use]
pub fn looks_like_pdf(content_type: Option<&str>, body: &[u8]) -> bool {
    let trimmed = trim_leading_ascii_whitespace(body);
    trimmed.starts_with(b"%PDF-")
        || content_type.is_some_and(|ct| ct.to_ascii_lowercase().contains("application/pdf"))
}

fn trim_leading_ascii_whitespace(bytes: &[u8]) -> &[u8] {
    let start = bytes
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .unwrap_or(bytes.len());
    &bytes[start..]
}

fn pdf_conversion_options() -> ConversionOptions {
    ConversionOptions {
        detect_headings: true,
        extract_tables: true,
        include_images: false,
        strip_running_headers_footers: true,
        reading_order_mode: ReadingOrderMode::ColumnAware,
        ..Default::default()
    }
}

/// Extract bounded Markdown from raw PDF bytes.
pub fn extract_pdf_markdown(
    bytes: &[u8],
    options: &PdfExtractOptions,
) -> Result<PdfMarkdown, CharlotteError> {
    let max_bytes = options.max_bytes.max(1);
    if bytes.len() > max_bytes {
        return Err(CharlotteError::msg(format!(
            "PDF exceeds maximum size of {max_bytes} bytes"
        )));
    }
    let max_pages = options.max_pages.max(1);
    let max_chars = options.max_markdown_chars.max(1);

    let doc = PdfDocument::from_bytes(bytes.to_vec())
        .map_err(|e| CharlotteError::msg(format!("pdf parse failed: {e}")))?;
    if doc.is_encrypted() && !doc.is_authenticated() {
        return Err(CharlotteError::msg(
            "PDF is encrypted and requires a password",
        ));
    }

    let pages_total = doc
        .page_count()
        .map_err(|e| CharlotteError::msg(format!("pdf page count failed: {e}")))?;
    let page_cap = pages_total.min(max_pages);
    let conv_opts = pdf_conversion_options();

    let mut markdown = String::new();
    let mut char_count = 0usize;
    let mut pages_extracted = 0usize;
    let mut hit_char_cap = false;

    for page_idx in 0..page_cap {
        let page_md = doc
            .to_markdown(page_idx, &conv_opts)
            .map_err(|e| CharlotteError::msg(format!("pdf page {} failed: {e}", page_idx + 1)))?;
        let trimmed = page_md.trim();
        pages_extracted += 1;
        if trimmed.is_empty() {
            continue;
        }
        if !markdown.is_empty() {
            let sep = "\n\n---\n\n";
            let sep_chars = sep.chars().count();
            if char_count + sep_chars >= max_chars {
                hit_char_cap = true;
                break;
            }
            markdown.push_str(sep);
            char_count += sep_chars;
        }

        let remaining = max_chars.saturating_sub(char_count);
        let page_chars = trimmed.chars().count();
        if page_chars > remaining {
            markdown.extend(trimmed.chars().take(remaining));
            hit_char_cap = true;
            break;
        }
        markdown.push_str(trimmed);
        char_count += page_chars;
    }

    let truncated = hit_char_cap || pages_total > max_pages;
    let note = if markdown.trim().is_empty() {
        Some("PDF has no extractable text layer; it may be scanned and require OCR.".to_string())
    } else {
        None
    };

    Ok(PdfMarkdown {
        markdown,
        pages_total,
        pages_extracted,
        truncated,
        note,
    })
}

/// Download a PDF over SSRF-checked HTTP and extract bounded Markdown.
pub async fn fetch_and_extract_pdf(
    url: &str,
    policy: &UrlPolicy,
    user_agent: &str,
    options: &PdfExtractOptions,
) -> Result<FetchedPdf, CharlotteError> {
    let max_bytes = options.max_bytes.max(1);
    let resp = fetch_bounded(url, policy, user_agent, max_bytes)
        .await
        .map_err(CharlotteError::from)?;
    if !(200..300).contains(&resp.status) {
        return Err(CharlotteError::msg(format!(
            "PDF fetch failed with HTTP status {}",
            resp.status
        )));
    }
    if !looks_like_pdf(resp.content_type.as_deref(), &resp.body) {
        let ct = resp.content_type.as_deref().unwrap_or("unknown");
        return Err(CharlotteError::msg(format!(
            "URL did not return a PDF (content-type: {ct})"
        )));
    }
    if !trim_leading_ascii_whitespace(&resp.body).starts_with(b"%PDF-") {
        return Err(CharlotteError::msg(
            "response claimed application/pdf but lacked a PDF header",
        ));
    }

    let opts = options.clone();
    let body = resp.body;
    let content = tokio::task::spawn_blocking(move || extract_pdf_markdown(&body, &opts))
        .await
        .map_err(|e| CharlotteError::msg(format!("pdf task failed: {e}")))??;

    Ok(FetchedPdf {
        final_url: resp.final_url,
        status: resp.status,
        content_type: resp.content_type,
        content,
    })
}

#[cfg(test)]
pub(crate) fn tests_helper_minimal_pdf(text: &str) -> Vec<u8> {
    let escaped = text
        .replace('\\', "\\\\")
        .replace('(', "\\(")
        .replace(')', "\\)");
    let stream = format!("BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET");
    let objects = [
        "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n".to_string(),
        "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n".to_string(),
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n".to_string(),
        format!(
            "4 0 obj\n<< /Length {} >>\nstream\n{stream}\nendstream\nendobj\n",
            stream.len()
        ),
        "5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".to_string(),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = vec![0usize];
    for obj in &objects {
        offsets.push(out.len());
        out.extend_from_slice(obj.as_bytes());
    }
    let xref_offset = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).as_bytes());
    for off in &offsets[1..] {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
            offsets.len()
        )
        .as_bytes(),
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    /// Build a minimal valid single-page PDF containing `Hello PDF world`.
    fn minimal_pdf_bytes(text: &str) -> Vec<u8> {
        tests_helper_minimal_pdf(text)
    }

    #[test]
    fn rejects_invalid_pdf_bytes() {
        let err = extract_pdf_markdown(b"not a pdf", &PdfExtractOptions::default())
            .expect_err("invalid PDF must fail");
        assert!(err.to_string().contains("pdf parse failed"));
    }

    #[test]
    fn rejects_oversized_pdf_bytes() {
        let opts = PdfExtractOptions {
            max_bytes: 8,
            ..Default::default()
        };
        let err = extract_pdf_markdown(b"%PDF-1.7 more bytes", &opts)
            .expect_err("oversized PDF must fail");
        assert!(err.to_string().contains("maximum size"));
    }

    #[test]
    fn extracts_markdown_from_minimal_pdf_and_truncates() {
        let pdf = minimal_pdf_bytes("Hello PDF world from Charlotte");
        let full = extract_pdf_markdown(&pdf, &PdfExtractOptions::default()).expect("extract");
        assert_eq!(full.pages_total, 1);
        assert_eq!(full.pages_extracted, 1);
        assert!(!full.truncated);
        assert!(full.markdown.contains("Hello PDF world from Charlotte"));

        let capped = extract_pdf_markdown(
            &pdf,
            &PdfExtractOptions {
                max_markdown_chars: 10,
                ..Default::default()
            },
        )
        .expect("capped");
        assert!(capped.truncated);
        assert_eq!(capped.markdown.chars().count(), 10);
    }

    #[tokio::test]
    async fn fetch_and_extract_pdf_rejects_html_paywall_and_parses_pdf() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/paywall.pdf"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/html")
                    .set_body_string("<html><body>Please log in</body></html>"),
            )
            .mount(&server)
            .await;

        let pdf = minimal_pdf_bytes("Paper abstract text");
        Mock::given(method("GET"))
            .and(path("/paper.pdf"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/pdf")
                    .set_body_bytes(pdf),
            )
            .mount(&server)
            .await;

        let policy = UrlPolicy {
            allow_host_suffixes: vec!["127.0.0.1".to_string()],
            block_private_ips: false,
        };

        let err = fetch_and_extract_pdf(
            &format!("{}/paywall.pdf", server.uri()),
            &policy,
            "charlotte-test",
            &PdfExtractOptions::default(),
        )
        .await
        .expect_err("HTML payload at .pdf URL must fail");
        assert!(err.to_string().contains("did not return a PDF"));

        let fetched = fetch_and_extract_pdf(
            &format!("{}/paper.pdf", server.uri()),
            &policy,
            "charlotte-test",
            &PdfExtractOptions::default(),
        )
        .await
        .expect("valid PDF should extract");
        assert!(fetched.content.markdown.contains("Paper abstract text"));
    }
}
