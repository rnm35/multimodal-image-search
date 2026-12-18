# Deploy spike: the API container on Lambda behind a Function URL, with thumbnails on S3
# behind CloudFront (corpus.tf). Throwaway by design; it exists to measure cold start,
# memory and limits before Phase 8 builds the real stack (custom domain, CI deploys).

terraform {
  required_version = ">= 1.10"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 6.0" }
  }
  # Local state on purpose: the spike is applied from one machine and destroyed afterwards.
}

variable "region" {
  type    = string
  default = "eu-north-1"
}

variable "project" {
  type    = string
  default = "imgsearch"
}

variable "image_tag" {
  description = "Tag of the API image in ECR; empty creates only the repository"
  type        = string
  default     = ""
}

variable "memory_mb" {
  type    = number
  default = 3008
}

variable "reserved_concurrency" {
  type    = number
  default = 2
}

variable "architecture" {
  type        = string
  default     = "x86_64"
  description = "CPU of the API and shard functions: x86_64, or arm64 (Graviton, about 20% cheaper per GB-second). The image must be built for it (image workflow, arch input)."
  validation {
    condition     = contains(["x86_64", "arm64"], var.architecture)
    error_message = "architecture must be x86_64 or arm64."
  }
}

variable "shards" {
  description = "Split the index across this many shard functions (0: the API holds it). The image must hold shards.json and shards/ (imgsearch index split)."
  type        = number
  default     = 0
}

variable "shard_memory_mb" {
  type    = number
  default = 2048
}

locals {
  shard_names = [for n in range(var.shards) : "${var.project}-shard-${n}"]
}

provider "aws" {
  region = var.region
  default_tags { tags = { project = var.project, managed_by = "terraform", stack = "spike" } }
}

resource "aws_ecr_repository" "api" {
  name                 = "${var.project}-api"
  image_tag_mutability = "IMMUTABLE"
  force_delete         = true
  image_scanning_configuration { scan_on_push = true }
}

resource "aws_ecr_lifecycle_policy" "api" {
  repository = aws_ecr_repository.api.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "keep the last 5 images"
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 5 }
      action       = { type = "expire" }
    }]
  })
}

data "aws_iam_policy_document" "lambda_trust" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "exec" {
  name               = "${var.project}-api-exec"
  assume_role_policy = data.aws_iam_policy_document.lambda_trust.json
}

resource "aws_iam_role_policy_attachment" "logs" {
  role       = aws_iam_role.exec.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

resource "aws_cloudwatch_log_group" "api" {
  name              = "/aws/lambda/${var.project}-api"
  retention_in_days = 14
}

resource "aws_lambda_function" "api" {
  count         = var.image_tag == "" ? 0 : 1
  function_name = "${var.project}-api"
  role          = aws_iam_role.exec.arn
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.api.repository_url}:${var.image_tag}"
  architectures = [var.architecture]
  memory_size   = var.memory_mb
  timeout       = 120
  environment {
    variables = merge(
      {
        AWS_LWA_ASYNC_INIT = "true"
        # Thumbnails come from CloudFront (corpus.tf), not from the function.
        IMGSEARCH_THUMBNAIL_BASE_URL = "https://${aws_cloudfront_distribution.thumbs.domain_name}/thumbs"
      },
      # The API becomes a router: it encodes queries and sends them to every shard.
      var.shards > 0 ? { IMGSEARCH_SHARDS = jsonencode([for name in local.shard_names : "lambda:${name}"]) } : {},
      # Captions come from the caption function (caption.tf).
      local.caption ? {
        IMGSEARCH_CAPTION                 = "lambda:${var.project}-caption"
        IMGSEARCH_CAPTION_TIMEOUT_SECONDS = "110"
      } : {},
      # Query understanding (understand.tf).
      local.understand_env,
      # Only the edge may call the API (see origin_secret_parameter below).
      local.origin_gate ? { IMGSEARCH_ORIGIN_SECRET_PARAMETER = var.origin_secret_parameter } : {},
    )
  }
  # Caps spend if the public URL is abused. New accounts may be too small to reserve any
  # (their whole account limit then acts as the cap): pass -1 there.
  reserved_concurrent_executions = var.reserved_concurrency
  logging_config {
    log_format = "Text"
    log_group  = aws_cloudwatch_log_group.api.name
  }
  depends_on = [aws_iam_role_policy_attachment.logs]
}

# The public Function URL stays open to the internet (Lambda has no IP allow-list for it),
# so the app checks a shared secret that only the Cloudflare Worker sends. The secret lives
# in an SSM SecureString you create (never in Terraform state):
#   aws ssm put-parameter --name /imgsearch/origin-secret --type SecureString --value ...
# and the same value goes in the Worker's ORIGIN_SECRET secret (infra/cloudflare/worker.js).
variable "origin_secret_parameter" {
  description = "SSM SecureString holding the edge's shared secret; \"\" turns the check off"
  type        = string
  default     = ""
}

locals {
  origin_gate = var.image_tag != "" && var.origin_secret_parameter != ""
}

resource "aws_iam_role_policy" "origin_secret" {
  count = local.origin_gate ? 1 : 0
  name  = "origin-secret"
  role  = aws_iam_role.exec.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = "ssm:GetParameter"
      Resource = "arn:aws:ssm:${var.region}:${data.aws_caller_identity.me.account_id}:parameter${var.origin_secret_parameter}"
    }]
  })
}

resource "aws_lambda_function_url" "api" {
  count              = var.image_tag == "" ? 0 : 1
  function_name      = aws_lambda_function.api[0].function_name
  authorization_type = "NONE"
}

# A public URL needs both permissions (required for function URLs since October 2025).
resource "aws_lambda_permission" "url" {
  count                  = var.image_tag == "" ? 0 : 1
  statement_id           = "public-url"
  action                 = "lambda:InvokeFunctionUrl"
  function_name          = aws_lambda_function.api[0].function_name
  principal              = "*"
  function_url_auth_type = "NONE"
}

resource "aws_lambda_permission" "invoke_via_url" {
  count                    = var.image_tag == "" ? 0 : 1
  statement_id             = "public-url-invoke"
  action                   = "lambda:InvokeFunction"
  function_name            = aws_lambda_function.api[0].function_name
  principal                = "*"
  invoked_via_function_url = true
}

# Shards: each holds one part of the index and answers only the API, which invokes them
# directly (no function URL), with their own role that can do nothing but write logs.
resource "aws_iam_role" "shard" {
  count              = var.shards > 0 ? 1 : 0
  name               = "${var.project}-shard-exec"
  assume_role_policy = data.aws_iam_policy_document.lambda_trust.json
}

resource "aws_iam_role_policy_attachment" "shard_logs" {
  count      = var.shards > 0 ? 1 : 0
  role       = aws_iam_role.shard[0].name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

resource "aws_cloudwatch_log_group" "shard" {
  count             = var.shards
  name              = "/aws/lambda/${local.shard_names[count.index]}"
  retention_in_days = 14
}

resource "aws_lambda_function" "shard" {
  count         = var.image_tag == "" ? 0 : var.shards
  function_name = local.shard_names[count.index]
  role          = aws_iam_role.shard[0].arn
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.api.repository_url}:${var.image_tag}"
  architectures = [var.architecture]
  memory_size   = var.shard_memory_mb
  timeout       = 120
  environment {
    variables = {
      AWS_LWA_ASYNC_INIT        = "true"
      AWS_LWA_PASS_THROUGH_PATH = "/events"
      IMGSEARCH_ROLE            = "shard"
      IMGSEARCH_DATA_DIR        = "/app/data/shards/${count.index}"
    }
  }
  logging_config {
    log_format = "Text"
    log_group  = aws_cloudwatch_log_group.shard[count.index].name
  }
  depends_on = [aws_iam_role_policy_attachment.shard_logs]
}

data "aws_iam_policy_document" "invoke_shards" {
  count = var.image_tag != "" && var.shards > 0 ? 1 : 0
  statement {
    actions   = ["lambda:InvokeFunction"]
    resources = aws_lambda_function.shard[*].arn
  }
}

resource "aws_iam_role_policy" "invoke_shards" {
  count  = var.image_tag != "" && var.shards > 0 ? 1 : 0
  name   = "invoke-shards"
  role   = aws_iam_role.exec.id
  policy = data.aws_iam_policy_document.invoke_shards[0].json
}

output "ecr_repository_url" {
  value = aws_ecr_repository.api.repository_url
}

output "function_url" {
  value = var.image_tag == "" ? null : aws_lambda_function_url.api[0].function_url
}
