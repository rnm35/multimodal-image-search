# BLIP captions: a function of its own, so the search function's image and start-up stay
# small. The API invokes it directly (no function URL); its role can only write logs. Its
# image (docker/api.Dockerfile, target `caption`) lives in its own repository, so the
# search repository's "keep the last 5" rule never expires it.

variable "caption_image_tag" {
  description = "Tag of the caption image in its ECR repository; empty: no caption function (the API answers 503)"
  type        = string
  default     = ""
}

variable "caption_memory_mb" {
  description = "Peak memory is 2.1 GB; Lambda's CPU share grows with memory"
  type        = number
  default     = 3008
}

locals {
  caption = var.image_tag != "" && var.caption_image_tag != ""
}

resource "aws_ecr_repository" "caption" {
  name                 = "${var.project}-caption"
  image_tag_mutability = "IMMUTABLE"
  force_delete         = true
  image_scanning_configuration { scan_on_push = true }
}

resource "aws_ecr_lifecycle_policy" "caption" {
  repository = aws_ecr_repository.caption.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "keep the last 2 images"
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 2 }
      action       = { type = "expire" }
    }]
  })
}

resource "aws_iam_role" "caption" {
  count              = local.caption ? 1 : 0
  name               = "${var.project}-caption-exec"
  assume_role_policy = data.aws_iam_policy_document.lambda_trust.json
}

resource "aws_iam_role_policy_attachment" "caption_logs" {
  count      = local.caption ? 1 : 0
  role       = aws_iam_role.caption[0].name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

resource "aws_cloudwatch_log_group" "caption" {
  name              = "/aws/lambda/${var.project}-caption"
  retention_in_days = 14
}

resource "aws_lambda_function" "caption" {
  count         = local.caption ? 1 : 0
  function_name = "${var.project}-caption"
  role          = aws_iam_role.caption[0].arn
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.caption.repository_url}:${var.caption_image_tag}"
  architectures = ["x86_64"]
  memory_size   = var.caption_memory_mb
  # A cold start loads ~900 MB of BLIP weights from the image: about 40 s once Lambda has
  # cached the image, longer on the first starts after a deploy.
  timeout = 120
  # Only the API calls it, and the API's own concurrency is capped.
  environment {
    variables = {
      AWS_LWA_ASYNC_INIT        = "true"
      AWS_LWA_PASS_THROUGH_PATH = "/events"
      IMGSEARCH_ROLE            = "caption"
    }
  }
  logging_config {
    log_format = "Text"
    log_group  = aws_cloudwatch_log_group.caption.name
  }
  depends_on = [aws_iam_role_policy_attachment.caption_logs]
}

data "aws_iam_policy_document" "invoke_caption" {
  count = local.caption ? 1 : 0
  statement {
    actions   = ["lambda:InvokeFunction"]
    resources = [aws_lambda_function.caption[0].arn]
  }
}

resource "aws_iam_role_policy" "invoke_caption" {
  count  = local.caption ? 1 : 0
  name   = "invoke-caption"
  role   = aws_iam_role.exec.id
  policy = data.aws_iam_policy_document.invoke_caption[0].json
}

output "caption_repository_url" {
  value = aws_ecr_repository.caption.repository_url
}
