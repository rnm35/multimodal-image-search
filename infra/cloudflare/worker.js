// The site on its own domain (imagesearch.manrajsandhu.dev): a Cloudflare Worker that
// forwards every request to the API's Lambda Function URL.
//
// Why a Worker: a Function URL cannot take a custom domain, and the CloudFront route
// (infra/spike/domain.tf) needs an ACM certificate in us-east-1, which the AWS Free plan
// blocks (it denies KMS there). A plain proxied CNAME will not do either: the Function URL
// routes on its own host name, and rewriting Host is an Enterprise-only Cloudflare feature.
// A Worker's fetch() sets Host from the URL it calls, so it works on the free plan.
//
// Cloudflare holds the domain's certificate; AWS still does all the work. Thumbnails keep
// coming straight from CloudFront (the API returns their absolute URLs).
//
// Cold starts: the page itself (GET /) is served from Cloudflare's cache, so it appears at
// once even when the function is cold, and each cached view refreshes the copy in the
// background, which also starts the function. The page's first API call then finds it
// starting or ready while the visitor types. Everything else goes straight through.
//
// The web app's files (/assets/*) are named by a hash of their contents, so they are cached
// at the edge for a year: a cached page then loads in full without waking the function.
//
// Search results: text, colour and category searches (GET) are cached at the edge for a
// day, keyed on the path and the sorted query parameters, so a repeated search is answered
// by Cloudflare without reaching Lambda (or, with understand=true, without paying for a
// Claude call). Only complete answers are cached: not errors, and not searches whose query
// understanding fell back. Lambda does not poll for new indexes, so results change only
// with a deploy that changes the index; bump SEARCH_CACHE_VERSION then (or purge the cache).
// Responses say x-search-cache: hit or miss, and a hit's timings_ms are those of the search
// that filled the cache, which the page says.
//
// Keep-warm: a cron trigger (Settings > Trigger events > Cron triggers: */5 * * * *) calls
// /readyz every 5 minutes, which wakes the router and both shards. It does not make a cold
// start faster; it makes visitors meet one rarely. Without the trigger it does nothing.
//
// Origin secret: the Function URL is public, so the API refuses requests that lack the
// x-origin-auth header (when deployed with origin_secret_parameter, infra/spike/main.tf).
// The Worker sends it from its ORIGIN_SECRET secret (Settings > Variables and Secrets >
// Add > Type: Secret), which must equal the SSM parameter's value. Without the secret the
// Worker sends no header, which works only while the API's check is off.
//
// Deploy: Workers & Pages > Create > Worker, paste this file, then Settings > Domains &
// Routes > Add > Custom domain: imagesearch.manrajsandhu.dev (Cloudflare adds the DNS
// record and certificate). Set ORIGIN if the Function URL changes.

const ORIGIN = "https://yzbfkpqii44knpao4zei6hdjdi0xdxhs.lambda-url.eu-north-1.on.aws";

// Hop-by-hop and Cloudflare-specific headers are not passed on.
const DROP = ["host", "connection", "keep-alive", "transfer-encoding", "upgrade", "cf-connecting-ip", "cf-ray", "cf-visitor", "cf-ipcountry", "cdn-loop"];

const PAGE_TTL = 86400; // seconds a cached page is kept; every view refreshes it anyway

const SEARCH_PATHS = new Set(["/api/v1/search/text", "/api/v1/search/colour", "/api/v1/search/category"]);
const SEARCH_TTL = 86400; // seconds a search result is kept
const SEARCH_CACHE_VERSION = "1"; // bump when a deploy changes the index

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    if (url.protocol === "http:") {
      url.protocol = "https:";
      return Response.redirect(url.toString(), 301);
    }
    if (request.method === "GET" && url.pathname === "/" && typeof caches !== "undefined") {
      return page(request, url, ctx, env);
    }
    if (request.method === "GET" && url.pathname.startsWith("/assets/") && typeof caches !== "undefined") {
      return asset(request, url, ctx, env);
    }
    if (request.method === "GET" && SEARCH_PATHS.has(url.pathname) && typeof caches !== "undefined") {
      return search(request, url, ctx, env);
    }
    return forward(request, url, env);
  },

  async scheduled(event, env, ctx) {
    ctx.waitUntil(
      fetch(ORIGIN + "/readyz", { headers: { "user-agent": "imagesearch-keep-warm", ...originAuth(env) } }).then(
        (response) => console.log(`keep-warm: /readyz ${response.status}`),
        (error) => console.log(`keep-warm failed: ${error}`),
      ),
    );
  },
};

// The page from the cache when there is a copy; refreshed in the background either way.
async function page(request, url, ctx, env) {
  const key = new Request(url.origin + "/", { method: "GET" });
  const cached = await caches.default.match(key);
  const refresh = forward(new Request(key, { headers: request.headers }), url, env).then(async (response) => {
    if (response.ok) {
      const copy = new Response(response.clone().body, response);
      copy.headers.set("cache-control", `public, max-age=${PAGE_TTL}`);
      await caches.default.put(key, copy);
    }
    return response;
  });
  if (cached) {
    ctx.waitUntil(refresh.catch(() => {}));
    const out = new Response(cached.body, cached);
    out.headers.set("cache-control", "no-cache"); // browsers ask again; the edge answers
    out.headers.set("x-page-cache", "hit");
    return out;
  }
  const response = await refresh;
  const out = new Response(response.body, response);
  out.headers.set("cache-control", "no-cache");
  out.headers.set("x-page-cache", "miss");
  return out;
}

// A web app file from the cache, or forwarded and kept (they never change under one name).
async function asset(request, url, ctx, env) {
  const key = new Request(url.origin + url.pathname, { method: "GET" });
  const cached = await caches.default.match(key);
  if (cached) return cached;
  const response = await forward(request, url, env);
  if (response.ok) ctx.waitUntil(caches.default.put(key, response.clone()));
  return response;
}

// The cache key of a search: its path and sorted parameters (q trimmed, as the API does).
function searchKey(url) {
  const params = [...url.searchParams].map(([name, value]) => [name, name === "q" ? value.trim() : value]);
  params.sort(([a, x], [b, y]) => (a < b ? -1 : a > b ? 1 : x < y ? -1 : x > y ? 1 : 0));
  const query = new URLSearchParams(params).toString();
  return `${url.origin}${url.pathname}?${query}&v=${SEARCH_CACHE_VERSION}`;
}

// A search from the cache when there is a copy; otherwise forwarded, and cached if complete.
async function search(request, url, ctx, env) {
  const key = new Request(searchKey(url), { method: "GET" });
  const cached = await caches.default.match(key);
  if (cached) {
    const out = new Response(cached.body, cached);
    out.headers.set("cache-control", "no-store"); // the edge holds it; browsers ask each time
    out.headers.set("x-search-cache", "hit");
    return out;
  }
  const response = await forward(request, url, env);
  if (!response.ok) return response;
  const text = await response.text();
  let complete = true;
  try {
    complete = JSON.parse(text).understanding?.source !== "fallback";
  } catch {
    complete = false;
  }
  if (complete) {
    const copy = new Response(text, response);
    copy.headers.set("cache-control", `public, max-age=${SEARCH_TTL}`);
    ctx.waitUntil(caches.default.put(key, copy));
  }
  const out = new Response(text, response);
  out.headers.set("cache-control", "no-store");
  out.headers.set("x-search-cache", complete ? "miss" : "bypass");
  return out;
}

// The shared secret header the API checks, when the Worker has one.
function originAuth(env) {
  return env && env.ORIGIN_SECRET ? { "x-origin-auth": env.ORIGIN_SECRET } : {};
}

// Forward a request to the function; redirects to the Function URL are rewritten.
async function forward(request, url, env) {
  const target = new URL(url.pathname + url.search, ORIGIN);
  const headers = new Headers(request.headers);
  for (const name of DROP) headers.delete(name);
  headers.delete("x-origin-auth"); // a visitor's own copy is never passed on
  for (const [name, value] of Object.entries(originAuth(env))) headers.set(name, value);
  headers.set("x-forwarded-host", url.host);
  headers.set("x-forwarded-proto", "https");
  const hasBody = !["GET", "HEAD"].includes(request.method);
  const response = await fetch(target, {
    method: request.method,
    headers,
    body: hasBody ? request.body : undefined,
    redirect: "manual",
    ...(hasBody ? { duplex: "half" } : {}), // streaming bodies (Node needs this; Workers ignore it)
  });
  const location = response.headers.get("location");
  if (location && location.startsWith(ORIGIN)) {
    const out = new Response(response.body, response);
    out.headers.set("location", "https://" + url.host + location.slice(ORIGIN.length));
    return out;
  }
  return response;
}
