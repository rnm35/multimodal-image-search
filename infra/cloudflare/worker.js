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
// Deploy: Workers & Pages > Create > Worker, paste this file, then Settings > Domains &
// Routes > Add > Custom domain: imagesearch.manrajsandhu.dev (Cloudflare adds the DNS
// record and certificate). Set ORIGIN if the Function URL changes.

const ORIGIN = "https://yzbfkpqii44knpao4zei6hdjdi0xdxhs.lambda-url.eu-north-1.on.aws";

// Hop-by-hop and Cloudflare-specific headers are not passed on.
const DROP = ["host", "connection", "keep-alive", "transfer-encoding", "upgrade", "cf-connecting-ip", "cf-ray", "cf-visitor", "cf-ipcountry", "cdn-loop"];

export default {
  async fetch(request) {
    const url = new URL(request.url);
    if (url.protocol === "http:") {
      url.protocol = "https:";
      return Response.redirect(url.toString(), 301);
    }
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
    // A redirect that points at the Function URL is rewritten to this domain.
    const location = response.headers.get("location");
    if (location && location.startsWith(ORIGIN)) {
      const out = new Response(response.body, response);
      out.headers.set("location", "https://" + url.host + location.slice(ORIGIN.length));
      return out;
    }
    return response;
  },
};
