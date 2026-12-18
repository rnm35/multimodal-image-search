# The site on its own domain (e.g. imagesearch.manrajsandhu.dev), with DNS at Cloudflare.
#
# NOT IN USE: the AWS Free plan denies KMS in us-east-1, so the ACM certificate CloudFront
# needs cannot be issued (stage 1 fails with AccessDeniedException). The domain is served by
# a Cloudflare Worker instead (infra/cloudflare/worker.js). This stays, off by default
# (domain = ""), for an account on the paid plan.
#
# A Lambda Function URL cannot take a custom domain, so a second CloudFront distribution
# fronts it: /thumbs/* comes from the corpus bucket (as on the thumbnails distribution,
# which is left as it is) and everything else goes to the API function, uncached. The page
# and the API stay on one origin.
#
# Two applies, because the certificate must be validated through Cloudflare in between:
#   1. domain = "imagesearch.example.dev": requests the certificate (us-east-1, as
#      CloudFront requires); add the `certificate_validation` record at Cloudflare.
#   2. domain_ready = true: waits for validation and creates the distribution; point the
#      domain at `site_target` with a CNAME (DNS only, not proxied).

variable "domain" {
  description = "The site's own domain; empty for none"
  type        = string
  default     = ""
}

variable "domain_ready" {
  description = "The certificate's validation record is in DNS: create the distribution"
  type        = bool
  default     = false
}

locals {
  site = var.domain != "" && var.image_tag != ""
  # https://abc.lambda-url.eu-north-1.on.aws/ -> abc.lambda-url.eu-north-1.on.aws
  api_origin = var.image_tag == "" ? "" : trimsuffix(trimprefix(aws_lambda_function_url.api[0].function_url, "https://"), "/")
}

provider "aws" {
  alias  = "us_east_1"
  region = "us-east-1"
  default_tags { tags = { project = var.project, managed_by = "terraform", stack = "spike" } }
}

resource "aws_acm_certificate" "site" {
  count             = local.site ? 1 : 0
  provider          = aws.us_east_1
  domain_name       = var.domain
  validation_method = "DNS"
  lifecycle { create_before_destroy = true }
}

resource "aws_acm_certificate_validation" "site" {
  count           = local.site && var.domain_ready ? 1 : 0
  provider        = aws.us_east_1
  certificate_arn = aws_acm_certificate.site[0].arn
  timeouts { create = "15m" }
}

data "aws_cloudfront_cache_policy" "disabled" {
  name = "Managed-CachingDisabled"
}

# Everything the viewer sent except Host: the Function URL routes on its own host name.
data "aws_cloudfront_origin_request_policy" "all_but_host" {
  name = "Managed-AllViewerExceptHostHeader"
}

resource "aws_cloudfront_distribution" "site" {
  count           = local.site && var.domain_ready ? 1 : 0
  enabled         = true
  comment         = "${var.project} site (${var.domain})"
  aliases         = [var.domain]
  price_class     = "PriceClass_100"
  http_version    = "http2and3"
  is_ipv6_enabled = true

  # Not compatible with origin_secret_parameter (main.tf) as it stands: CloudFront would
  # need the secret as a custom_header here, which puts it in Terraform state. This route
  # is unused while the Worker serves the domain.
  origin {
    origin_id   = "api"
    domain_name = local.api_origin
    custom_origin_config {
      http_port              = 80
      https_port             = 443
      origin_protocol_policy = "https-only"
      origin_ssl_protocols   = ["TLSv1.2"]
      # A cold start loads the model and index shards: measured at up to 37 s. 60 s is the
      # most CloudFront allows without a quota increase.
      origin_read_timeout = 60
    }
  }

  origin {
    origin_id                = "corpus"
    domain_name              = aws_s3_bucket.corpus.bucket_regional_domain_name
    origin_access_control_id = aws_cloudfront_origin_access_control.corpus.id
  }

  default_cache_behavior {
    target_origin_id         = "api"
    viewer_protocol_policy   = "redirect-to-https"
    allowed_methods          = ["GET", "HEAD", "OPTIONS", "PUT", "POST", "PATCH", "DELETE"]
    cached_methods           = ["GET", "HEAD"]
    cache_policy_id          = data.aws_cloudfront_cache_policy.disabled.id
    origin_request_policy_id = data.aws_cloudfront_origin_request_policy.all_but_host.id
    compress                 = true
  }

  ordered_cache_behavior {
    path_pattern           = "/thumbs/*"
    target_origin_id       = "corpus"
    viewer_protocol_policy = "redirect-to-https"
    allowed_methods        = ["GET", "HEAD"]
    cached_methods         = ["GET", "HEAD"]
    cache_policy_id        = data.aws_cloudfront_cache_policy.optimized.id
    compress               = false
  }

  restrictions {
    geo_restriction { restriction_type = "none" }
  }

  viewer_certificate {
    acm_certificate_arn      = aws_acm_certificate_validation.site[0].certificate_arn
    ssl_support_method       = "sni-only"
    minimum_protocol_version = "TLSv1.2_2021"
  }
}

output "certificate_validation" {
  description = "Add at Cloudflare (DNS only) before the second apply"
  value = local.site ? [for o in aws_acm_certificate.site[0].domain_validation_options : {
    type  = o.resource_record_type
    name  = o.resource_record_name
    value = o.resource_record_value
  }] : null
}

output "site_target" {
  description = "Point the domain here with a CNAME at Cloudflare (DNS only)"
  value       = local.site && var.domain_ready ? aws_cloudfront_distribution.site[0].domain_name : null
}
