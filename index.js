import express from "express";
import expressLayouts from "express-ejs-layouts";
import sqlite3 from "sqlite3";
import { open } from "sqlite";
import { createHash } from "crypto";

// use global fetch if present; else node-fetch (ESM)
const fetchFn = globalThis.fetch || (await import("node-fetch")).default;

// ---------- config ----------
const OPENAI_API_KEY = process.env.OPENAI_API_KEY || "";
const OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses";
const MODEL = process.env.DISCOVER_MODEL || "gpt-5-mini"; // or "gpt-4o"
const PORT = Number(process.env.PORT) || 3000;
// keep hard cap small to avoid rate limits
const MAX_RESULTS = Number(process.env.MAX_LISTINGS_PER_DISCOVER || 2);

if (!OPENAI_API_KEY) {
  console.warn("⚠️  Set OPENAI_API_KEY in Replit Secrets.");
}

// ---------- app & db ----------
const app = express();
app.set("view engine", "ejs");
app.use(expressLayouts);
app.set("layout", "layout");
app.use(express.urlencoded({ extended: true }));
app.use(express.json());

// tiny client fallback if HTMX doesn't run
app.get("/client.js", (_req, res) => {
  res.setHeader("Content-Type", "application/javascript");
  res.send(`
  (function(){
    const form = document.querySelector('form[action="/discover"]');
    if (!form) return;
    form.addEventListener('submit', async function(ev){
      if (window.htmx) return; // let HTMX handle if present
      ev.preventDefault();
      const fd = new FormData(form);
      const resp = await fetch('/discover', { method: 'POST', body: fd });
      const html = await resp.text();
      const wrap = document.querySelector('#table-wrap');
      if (wrap) wrap.outerHTML = html;
    });
  })();
  `);
});

// DB init
const db = await open({ filename: "rent.db", driver: sqlite3.Database });
await db.exec(`
CREATE TABLE IF NOT EXISTS listings (
  id TEXT PRIMARY KEY,
  url TEXT UNIQUE,
  source TEXT,
  address TEXT, city TEXT, state TEXT, zip TEXT,
  price INTEGER, beds REAL, baths REAL, sqft INTEGER,
  unit_type TEXT, pets TEXT, amenities_json TEXT, available_date TEXT,
  contact_email TEXT, contact_phone TEXT,
  posted_date TEXT, days_on_market INTEGER,
  fetched_at TEXT, citations_json TEXT
);
CREATE TABLE IF NOT EXISTS negotiation_factors (
  listing_id TEXT PRIMARY KEY REFERENCES listings(id) ON DELETE CASCADE,
  market_avg_rent INTEGER,
  ask_vs_market_pct REAL,
  price_drop_14d INTEGER,
  vacancy_proxy REAL,
  seasonality_idx REAL,
  month_end INTEGER,
  commute_time_min INTEGER,
  leverage_score REAL,
  anchor_price INTEGER,
  reservation_price INTEGER,
  concession_curve TEXT,
  tone TEXT
);
`);

console.log("🟢 Server up. Model:", MODEL);

// ---------- helpers ----------
const SYSTEM_PROMPT = `
You are a rentals scout.

Use the web_search tool to find CURRENT apartment listings that match the user's constraints.

Rules:
- Perform at most 100 web_search calls total.
- After searching, output ONLY a JSON object with shape:
  {
    "listings": [
      {
        "url": "https://...",
        "source": "domain.tld",
        "address": "...",
        "city": "...",
        "state": "...",
        "zip": "...",
        "price": 0,
        "beds": 0,
        "baths": 0,
        "sqft": 0,
        "unit_type": "...",
        "pets": "...",
        "amenities": ["..."],
        "available_date": "...",
        "contact_email": "...",
        "contact_phone": "...",
        "posted_date": "...",
        "days_on_market": 0,
        "citations": ["https://..."]
      }
    ]
  }
- Return AT MOST 2 listings in that array.
- Populate all fields you can find, or omit them if unknown.
- If you find no matches, return: { "listings": [] }

No extra commentary—JSON only.
`.trim();

function sha16(s) {
  return createHash("sha256").update(s).digest("hex").slice(0, 16);
}

// try to pull a string JSON blob from Responses payload
function extractOutputText(payload) {
  if (payload?.output_text) return payload.output_text;
  try {
    const part = payload.output?.[0]?.content?.[0];
    if (part && (part.type === "output_text" || part.type === "text")) {
      return part.text || "{}";
    }
  } catch {}
  return "{}";
}

// Print every event, and for `message` events dump the full content array (no truncation)
function logAllEvents(payload) {
  const out = Array.isArray(payload?.output) ? payload.output : [];
  console.log(`🧭 output events: ${out.length}`);

  out.forEach((ev, i) => {
    const t = ev?.type || (ev?.role ? "message" : "unknown");
    console.log(
      `[${i}] type=${t} id=${ev?.id || ""} role=${ev?.role || ""} status=${ev?.status || ""}`
    );

    if (t === "web_search_call") {
      console.log("  action:", JSON.stringify(ev.action, null, 2));
      return;
    }

    if (t === "message") {
      // 👇 Full dump of the message content array (includes output_text + annotations)
      console.log("  FULL message.content:");
      console.log(JSON.stringify(ev.content ?? [], null, 2));

      // Convenience: also show concatenated output_text (if present)
      const texts = (ev.content ?? [])
        .filter(p => p?.type === "output_text" && typeof p.text === "string")
        .map(p => p.text);
      if (texts.length) {
        console.log("  ---- concatenated output_text ----");
        console.log(texts.join("\n\n---\n\n"));
      }
      return;
    }

    // Other event types (tool_call, tool_result, etc.)
    console.log("  event payload:", JSON.stringify(ev, null, 2));
  });
}

// factors (simple heuristics for demo)
function seasonalityIndex(d = new Date()) {
  const m = d.getUTCMonth() + 1;
  const map = {1:0.95,2:0.96,3:0.98,4:1.00,5:1.02,6:1.04,7:1.05,8:1.05,9:1.02,10:1.00,11:0.98,12:0.96};
  return map[m] ?? 1.0;
}
function monthEndFlag(d = new Date()) { return d.getUTCDate() >= 27 ? 1 : 0; }
function pctOverMarket(ask, market) {
  if (!ask || !market || market <= 0) return null;
  return Math.round((100 * (ask - market) / market) * 100) / 100;
}
function leverageScore(dom, vacancy, monthEnd, askDeltaPct) {
  dom = Math.max(0, Number(dom || 0));
  vacancy = Math.max(0, Math.min(1, Number(vacancy || 0)));
  const domTerm = Math.min(40, dom * 1.2);
  const vacTerm = vacancy * 30;
  const meTerm  = monthEnd ? 8 : 0;
  const overTerm = Math.max(0, Number(askDeltaPct || 0) * 1.5);
  return Math.max(0, Math.min(100, domTerm + vacTerm + meTerm + overTerm));
}
function derivePolicyDefaults(marketAvg, askPrice, vacancy, monthEnd) {
  let anchor;
  if (marketAvg) anchor = Math.max(Math.trunc(marketAvg * 0.98), Math.trunc((askPrice || marketAvg) * 0.95));
  else anchor = Math.trunc((askPrice || 0) * 0.97);
  anchor = Math.max(anchor, 0);
  const reservation = Math.trunc(anchor * 0.90);
  const curve = vacancy >= 0.10 ? "geo-slow" : "linear";
  const tone  = (vacancy >= 0.10 || monthEnd) ? "firm" : "warm";
  return { anchor, reservation, curve, tone };
}
function estimateMarketAvg(row) {
  const p = row.price;
  return (typeof p === "number" && p > 0) ? Math.trunc(p * 0.97) : null;
}
function estimateVacancyProxy(row) {
  const z = String(row.zip || "");
  return z.endsWith("01") || z.endsWith("02") || z.endsWith("03") ? 0.12 : 0.08;
}
function detectPriceDropFromCites(row) {
  const cites = (row.citations || []).join(" ").toLowerCase();
  return cites.includes("drop") ? 1 : 0;
}

// ---------- OpenAI (web_search + JSON in output_text) ----------
async function discoverWithWebSearch(prefs) {
  const userPrompt =
    `Find listings in ${prefs.location} priced ≤ ${prefs.max_price}, ` +
    `beds ≥ ${prefs.min_beds}, baths ≥ ${prefs.min_baths}, ` +
    `move-in after ${prefs.move_in || "n/a"}. Must-haves: ${JSON.stringify(prefs.must_haves)}.\n\n` +
    `Return at most 2 results.`; // reinforce the cap

  // Simplified: only web_search (no custom function tools)
  const body = {
    model: MODEL,
    input: [
      { role: "system", content: SYSTEM_PROMPT },
      { role: "user",   content: userPrompt }
    ],
    tools: [{ type: "web_search" }], // keep browsing enabled
    tool_choice: "auto",
    max_output_tokens: 100000
  };

  const resp = await fetchFn(OPENAI_RESPONSES_URL, {
    method: "POST",
    headers: { "Authorization": `Bearer ${OPENAI_API_KEY}`, "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });

  // status & rate limit headers can be useful while tuning
  console.log("OpenAI status:", resp.status, {
    reqRemain: resp.headers.get("x-ratelimit-remaining-requests"),
    tokRemain: resp.headers.get("x-ratelimit-remaining-tokens")
  });

  if (!resp.ok) {
    console.error("OpenAI error:", await resp.text());
    return [];
  }

  const data = await resp.json();
  logAllEvents(data); // shows the search steps

  // Expect STRICT JSON in output_text per our prompt
  let items = [];
  try {
    const text = extractOutputText(data);
    const obj = JSON.parse(text || "{}");
    if (Array.isArray(obj?.listings)) items = obj.listings;
  } catch (e) {
    console.error("JSON parse failed:", e);
  }

  // normalize & cap
  const seen = new Set();
  const cleaned = [];
  for (const it of items) {
    const url = (it?.url || "").trim();
    if (!url || seen.has(url)) continue;
    seen.add(url);
    cleaned.push({
      id: sha16(url),
      url,
      source: (it.source || (safeHost(url))).slice(0, 32),
      address: it.address || null,
      city: it.city || null,
      state: it.state || null,
      zip: it.zip || null,
      price: it.price ?? null,
      beds: it.beds ?? null,
      baths: it.baths ?? null,
      sqft: it.sqft ?? null,
      unit_type: it.unit_type || null,
      pets: it.pets || null,
      amenities: Array.isArray(it.amenities) ? it.amenities : [],
      available_date: it.available_date || null,
      contact_email: it.contact_email || null,
      contact_phone: it.contact_phone || null,
      posted_date: it.posted_date || null,
      days_on_market: it.days_on_market ?? null,
      citations: Array.isArray(it.citations) ? it.citations : (url ? [url] : [])
    });
    if (cleaned.length >= MAX_RESULTS) break;
  }
  return cleaned;
}

function safeHost(u) {
  try { return new URL(u).hostname; } catch { return ""; }
}

// ---------- routes ----------
app.get("/", async (_req, res) => {
  const rows = await queryRows();
  res.render("index", { rows }); // full page
});

app.post("/discover", async (req, res) => {
  console.log("→ POST /discover", req.body);
  try {
    const prefs = {
      location: (req.body.location || "").trim(),
      max_price: Number(req.body.max_price || 0),
      min_beds: Number(req.body.min_beds || 1),
      min_baths: Number(req.body.min_baths || 1),
      move_in: (req.body.move_in || "").trim() || null,
      must_haves: String(req.body.must_haves || "").split(",").map(s => s.trim()).filter(Boolean)
    };

    const listings = await discoverWithWebSearch(prefs);
    const now = new Date().toISOString();

    for (const L of listings) {
      await db.run(
        `INSERT OR IGNORE INTO listings
         (id,url,source,address,city,state,zip,price,beds,baths,sqft,unit_type,pets,amenities_json,
          available_date,contact_email,contact_phone,posted_date,days_on_market,fetched_at,citations_json)
         VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)`,
        [
          L.id, L.url, L.source, L.address, L.city, L.state, L.zip,
          L.price, L.beds, L.baths, L.sqft, L.unit_type, L.pets,
          JSON.stringify(L.amenities || []), L.available_date, L.contact_email, L.contact_phone,
          L.posted_date, L.days_on_market, now, JSON.stringify(L.citations || [])
        ]
      );

      const market = estimateMarketAvg(L);
      const delta  = pctOverMarket(L.price, market);
      const vacancy = estimateVacancyProxy(L);
      const season  = seasonalityIndex();
      const me      = monthEndFlag();
      const priceDrop = detectPriceDropFromCites(L);
      const dom = Number(L.days_on_market || 0);
      const lev = leverageScore(dom, vacancy, me, delta);
      const { anchor, reservation, curve, tone } = derivePolicyDefaults(market, L.price, vacancy, me);

      await db.run(
        `INSERT OR REPLACE INTO negotiation_factors
         (listing_id, market_avg_rent, ask_vs_market_pct, price_drop_14d, vacancy_proxy, seasonality_idx,
          month_end, commute_time_min, leverage_score, anchor_price, reservation_price, concession_curve, tone)
         VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)`,
        [L.id, market, delta, priceDrop, vacancy, season, me, null, lev, anchor, reservation, curve, tone]
      );
    }

    const rows = await queryRows();
    res.render("table", { rows, layout: false }); // partial for HTMX swap
  } catch (err) {
    console.error("POST /discover error:", err);
    const rows = await queryRows().catch(() => []);
    res.status(200).render("table", { rows, layout: false });
  }
});

app.get("/health", (_req, res) => res.send("ok"));

// ---------- query ----------
async function queryRows() {
  return db.all(`
    SELECT l.id, l.url, l.source,
           COALESCE(l.address,'') AS address, COALESCE(l.city,'') AS city,
           COALESCE(l.state,'') AS state, COALESCE(l.zip,'') AS zip,
           COALESCE(l.price,0) AS price, COALESCE(l.beds,0) AS beds, COALESCE(l.baths,0) AS baths,
           COALESCE(nf.leverage_score,0) AS leverage, COALESCE(nf.tone,'') AS tone,
           COALESCE(nf.concession_curve,'') AS curve, COALESCE(nf.anchor_price,0) AS anchor,
           COALESCE(nf.reservation_price,0) AS floor
    FROM listings l
    LEFT JOIN negotiation_factors nf ON nf.listing_id = l.id
    ORDER BY leverage DESC
  `);
}

// ---------- start ----------
app.listen(PORT, "0.0.0.0", () => console.log(`✅ Running on ${PORT}`));
