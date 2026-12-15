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
// Keep-warm: a cron trigger (Settings > Trigger events > Cron triggers: */5 * * * *) calls
// /readyz every 5 minutes, which wakes the router and both shards. It does not make a cold
// start faster; it makes visitors meet one rarely. Without the trigger it does nothing.
//
// Deploy: Workers & Pages > Create > Worker, paste this file, then Settings > Domains &
// Routes > Add > Custom domain: imagesearch.manrajsandhu.dev (Cloudflare adds the DNS
// record and certificate). Set ORIGIN if the Function URL changes.

const ORIGIN = "https://yzbfkpqii44knpao4zei6hdjdi0xdxhs.lambda-url.eu-north-1.on.aws";

// Hop-by-hop and Cloudflare-specific headers are not passed on.
const DROP = ["host", "connection", "keep-alive", "transfer-encoding", "upgrade", "cf-connecting-ip", "cf-ray", "cf-visitor", "cf-ipcountry", "cdn-loop"];

const PAGE_TTL = 86400; // seconds a cached page is kept; every view refreshes it anyway

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    if (url.protocol === "http:") {
      url.protocol = "https:";
      return Response.redirect(url.toString(), 301);
    }
    if (request.method === "GET" && url.pathname === "/" && typeof caches !== "undefined") {
      return page(request, url, ctx);
    }
    return forward(request, url);
  },

  async scheduled(event, env, ctx) {
    ctx.waitUntil(
      fetch(ORIGIN + "/readyz", { headers: { "user-agent": "imagesearch-keep-warm" } }).then(
        (response) => console.log(`keep-warm: /readyz ${response.status}`),
        (error) => console.log(`keep-warm failed: ${error}`),
      ),
    );
  },
};

// The page from the cache when there is a copy; refreshed in the background either way.
async function page(request, url, ctx) {
  const key = new Request(url.origin + "/", { method: "GET" });
  const cached = await caches.default.match(key);
  const refresh = forward(new Request(key, { headers: request.headers }), url).then(async (response) => {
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

// Forward a request to the function; redirects to the Function URL are rewritten.
async function forward(request, url) {
  const target = new URL(url.pathname + url.search, ORIGIN);
  const headers = new Headers(request.headers);
  for (const name of DROP) headers.delete(name);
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
