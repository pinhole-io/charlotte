/// Every distinct `a[href]` on the page, including off-screen links. Cap 1500.
pub(super) const GET_LINKS_JS: &str = r#"
() => {
  function charlotteRegion(el) {
    if (el.closest('nav, header, footer, aside, [role="navigation"], [role="banner"], [role="contentinfo"], .mw-indicators, .mw-indicator, .hatnote, #toc, .toc, .vector-toc, [role="note"], #leftbar, .leftbar, [id="leftbar"]')) {
      return "nav";
    }
    const box = el.getBoundingClientRect();
    const vw = window.innerWidth || 0;
    const vh = window.innerHeight || 0;
    if (vw > 0 && box.right > 0 && box.right < vw * 0.22) return "nav";
    if (vh > 0 && box.top > vh * 0.88) return "nav";
    if (el.closest('main, [role="main"], article, #center, .col, #table')) {
      return "content";
    }
    return "content";
  }
  function charlotteHeadingText(node) {
    const tag = (node.tagName || "").toUpperCase();
    if (/^H[2-6]$/.test(tag)) {
      return (node.innerText || "").replace(/\s+/g, " ").trim().slice(0, 60);
    }
    return "";
  }
  function charlotteSection(el) {
    let node = el;
    while (node) {
      let prev = node.previousElementSibling;
      while (prev) {
        const own = charlotteHeadingText(prev);
        if (own) return own;
        const heading = prev.querySelector ? prev.querySelector("h2,h3,h4,h5,h6") : null;
        if (heading) {
          const text = charlotteHeadingText(heading);
          if (text) return text;
        }
        prev = prev.previousElementSibling;
      }
      node = node.parentElement;
    }
    return "";
  }
  function charlotteInViewport(r) {
    const vh = window.innerHeight || 0;
    const vw = window.innerWidth || 0;
    return r.bottom > 0 && r.top < vh && r.right > 0 && r.left < vw;
  }
  function charlotteCleanText(root) {
    const blockTags = new Set([
      "ADDRESS", "ARTICLE", "ASIDE", "BLOCKQUOTE", "DD", "DIV", "DL", "DT",
      "FIELDSET", "FIGCAPTION", "FIGURE", "FOOTER", "FORM", "H1", "H2", "H3",
      "H4", "H5", "H6", "HEADER", "HR", "LI", "MAIN", "NAV", "OL", "P", "PRE",
      "SECTION", "TABLE", "TBODY", "TD", "TH", "THEAD", "TR", "UL"
    ]);
    const skipSelector =
      "nav, aside, footer, header, script, style, noscript, svg, template, [hidden], [aria-hidden='true'], #toc, .toc, .vector-toc, .navbox, .mw-empty-elt, .hatnote";
    const out = [];
    function walk(node) {
      if (!node) return;
      if (node.nodeType === 3) {
        const t = (node.nodeValue || "").replace(/\s+/g, " ").trim();
        if (t) out.push(t);
        return;
      }
      if (node.nodeType !== 1) return;
      if (node.matches && node.matches(skipSelector)) return;
      const st = window.getComputedStyle(node);
      if (st.display === "none" || st.visibility === "hidden" || st.opacity === "0") {
        return;
      }
      const isBlock = blockTags.has(node.tagName);
      if (isBlock && out.length && out[out.length - 1] !== "\n") {
        out.push("\n");
      }
      for (const child of node.childNodes) {
        walk(child);
      }
      if (isBlock && out.length && out[out.length - 1] !== "\n") {
        out.push("\n");
      }
    }
    walk(root);
    return out
      .join(" ")
      .replace(/ *\n */g, "\n")
      .replace(/\n{3,}/g, "\n\n")
      .trim();
  }
  function charlottePageText() {
    const root =
      document.querySelector('#mw-content-text .mw-parser-output') ||
      document.querySelector("article") ||
      document.querySelector("main") ||
      document.querySelector('[role="main"]') ||
      document.querySelector('#content') ||
      document.body;
    if (!root) return "";
    const prose = [];
    for (const p of root.querySelectorAll("p")) {
      if (p.closest("nav, aside, footer, #toc, .toc, .vector-toc, .navbox, .mw-empty-elt, .hatnote")) {
        continue;
      }
      const text = (p.innerText || "").trim();
      if (text) prose.push(text);
    }
    const proseText = prose.join("\n\n");
    const cleanRootText = charlotteCleanText(root) || (root.innerText || "").trim();
    if (proseText.length >= 400 && proseText.length * 2 >= cleanRootText.length) {
      return proseText;
    }
    return cleanRootText;
  }
  document.querySelectorAll("[data-charlotte-tid]").forEach((el) => {
    el.removeAttribute("data-charlotte-tid");
  });
  const out = [];
  const seen = new Set();
  const nodes = document.querySelectorAll("a[href]");
  let n = 0;
  for (const el of nodes) {
    if (n >= 1500) break;
    const href = el.href || el.getAttribute("href") || "";
    if (!href || href.toLowerCase().startsWith("javascript:")) continue;
    if (seen.has(href)) continue;
    const label = (
      el.innerText ||
      el.getAttribute("aria-label") ||
      el.getAttribute("title") ||
      href ||
      ""
    )
      .replace(/\s+/g, " ")
      .trim();
    if (!label) continue;
    seen.add(href);
    n += 1;
    const id = "t" + n;
    el.setAttribute("data-charlotte-tid", id);
    const r = el.getBoundingClientRect();
    out.push({
      id,
      kind: "link",
      label,
      href,
      region: charlotteRegion(el),
      section: charlotteSection(el),
      in_viewport: charlotteInViewport(r),
    });
  }
  const body = charlottePageText();
  const y = Math.round(window.scrollY || document.documentElement.scrollTop || 0);
  const vh = Math.round(window.innerHeight || 0);
  const h = Math.round(Math.max(
    document.documentElement.scrollHeight || 0,
    document.body ? document.body.scrollHeight : 0
  ));
  const slack = 8;
  return {
    title: document.title || "",
    url: location.href || "",
    markdown: body.slice(0, 8000),
    targets: out,
    scroll_y: y,
    viewport_h: vh,
    scroll_height: h,
    at_top: y <= slack,
    at_bottom: y + vh >= h - slack,
  };
}
"#;
