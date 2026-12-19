# Corpus storage: one private S3 bucket holds the thumbnails and every published index
# version (copies of the corpus built on the PC). CloudFront serves the thumbnails only;
# the indexes and metadata in the same bucket stay private.
#
# Uploading is done with the AWS CLI (see docs/serving.md), not by Terraform, so state stays small.

data "aws_caller_identity" "me" {}

resource "aws_s3_bucket" "corpus" {
  bucket = "${var.project}-corpus-${data.aws_caller_identity.me.account_id}"
  # Everything in it is a copy of data kept on the PC, so `destroy` may empty it.
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "corpus" {
  bucket                  = aws_s3_bucket.corpus.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_ownership_controls" "corpus" {
  bucket = aws_s3_bucket.corpus.id
  rule { object_ownership = "BucketOwnerEnforced" }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "corpus" {
  bucket = aws_s3_bucket.corpus.id
  rule {
    apply_server_side_encryption_by_default { sse_algorithm = "AES256" }
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "corpus" {
  bucket = aws_s3_bucket.corpus.id
  rule {
    id     = "abort-unfinished-uploads"
    status = "Enabled"
    filter {}
    abort_incomplete_multipart_upload { days_after_initiation = 2 }
  }
}

resource "aws_cloudfront_origin_access_control" "corpus" {
  name                              = "${var.project}-corpus"
  origin_access_control_origin_type = "s3"
  signing_behavior                  = "always"
  signing_protocol                  = "sigv4"
}

data "aws_cloudfront_cache_policy" "optimized" {
  name = "Managed-CachingOptimized"
}

resource "aws_cloudfront_distribution" "thumbs" {
  enabled         = true
  comment         = "${var.project} thumbnails"
  price_class     = "PriceClass_100" # Europe and North America edges only: the cheapest
  http_version    = "http2and3"
  is_ipv6_enabled = true

  origin {
    origin_id                = "corpus"
    domain_name              = aws_s3_bucket.corpus.bucket_regional_domain_name
    origin_access_control_id = aws_cloudfront_origin_access_control.corpus.id
  }

  default_cache_behavior {
    target_origin_id       = "corpus"
    viewer_protocol_policy = "redirect-to-https"
    allowed_methods        = ["GET", "HEAD"]
    cached_methods         = ["GET", "HEAD"]
    cache_policy_id        = data.aws_cloudfront_cache_policy.optimized.id
    compress               = false # WebP is already compressed
  }

  restrictions {
    geo_restriction { restriction_type = "none" }
  }

  viewer_certificate { cloudfront_default_certificate = true }
}

# CloudFront (both distributions) may read thumbs/ and nothing else; nobody else may read
# anything.
data "aws_iam_policy_document" "corpus" {
  statement {
    sid       = "CloudFrontReadsThumbnails"
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.corpus.arn}/thumbs/*"]
    principals {
      type        = "Service"
      identifiers = ["cloudfront.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "AWS:SourceArn"
      values   = concat([aws_cloudfront_distribution.thumbs.arn], aws_cloudfront_distribution.site[*].arn)
    }
  }
  statement {
    sid     = "HttpsOnly"
    effect  = "Deny"
    actions = ["s3:*"]
    resources = [
      aws_s3_bucket.corpus.arn,
      "${aws_s3_bucket.corpus.arn}/*",
    ]
    principals {
      type        = "*"
      identifiers = ["*"]
    }
    condition {
      test     = "Bool"
      variable = "aws:SecureTransport"
      values   = ["false"]
    }
  }
}

resource "aws_s3_bucket_policy" "corpus" {
  bucket     = aws_s3_bucket.corpus.id
  policy     = data.aws_iam_policy_document.corpus.json
  depends_on = [aws_s3_bucket_public_access_block.corpus]
}

output "corpus_bucket" {
  value = aws_s3_bucket.corpus.bucket
}

output "thumbnail_base_url" {
  value = "https://${aws_cloudfront_distribution.thumbs.domain_name}/thumbs"
}
