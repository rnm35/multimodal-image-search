# Query understanding (imgsearch.understand): the API calls Claude to rewrite a text query
# when the request asks for it. Off unless understand_model is set. The search agent and the
# questions about the collection (agent_model, ask_model) share its key, table and daily cap.
#
# The API key is an SSM SecureString created by hand, outside Terraform, so its value never
# enters the plan or the state:
#   aws ssm put-parameter --name /imgsearch/anthropic-api-key --type SecureString --value ...
# The function may read only that parameter. Spending is counted per UTC day in a DynamoDB
# table shared by every instance; past the daily limit, queries are searched as typed.

variable "understand_model" {
  description = "Claude model for query understanding; empty: off (understand=true answers 400)"
  type        = string
  default     = ""
}

variable "agent_model" {
  description = "Claude model for the search agent (POST /api/v1/agent); empty: off. Needs understand_model set, as it shares its key and spend cap"
  type        = string
  default     = ""
}

variable "ask_model" {
  description = "Claude model for questions about the collection (GET /api/v1/ask); empty: off. Needs understand_model set, as it shares its key and spend cap"
  type        = string
  default     = ""
}

variable "understand_daily_limit_usd" {
  description = "Spending cap per UTC day for query understanding"
  type        = number
  default     = 1
}

variable "anthropic_key_parameter" {
  description = "Name of the SSM SecureString parameter that holds the Anthropic API key"
  type        = string
  default     = "/imgsearch/anthropic-api-key"
}

locals {
  understand = var.image_tag != "" && var.understand_model != ""
  understand_env = local.understand ? {
    IMGSEARCH_UNDERSTAND_MODEL           = var.understand_model
    IMGSEARCH_UNDERSTAND_DAILY_LIMIT_USD = tostring(var.understand_daily_limit_usd)
    IMGSEARCH_UNDERSTAND_BUDGET_TABLE    = aws_dynamodb_table.spend[0].name
    IMGSEARCH_ANTHROPIC_KEY_PARAMETER    = var.anthropic_key_parameter
    IMGSEARCH_AGENT_MODEL                = var.agent_model
    IMGSEARCH_ASK_MODEL                  = var.ask_model
  } : {}
}

resource "aws_dynamodb_table" "spend" {
  count        = local.understand ? 1 : 0
  name         = "${var.project}-llm-spend"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "day"
  attribute {
    name = "day"
    type = "S"
  }
  ttl {
    attribute_name = "expires"
    enabled        = true
  }
}

data "aws_iam_policy_document" "understand" {
  count = local.understand ? 1 : 0
  statement {
    actions   = ["dynamodb:GetItem", "dynamodb:UpdateItem"]
    resources = [aws_dynamodb_table.spend[0].arn]
  }
  statement {
    # Decryption with the AWS-managed aws/ssm key is allowed through SSM by that key's policy.
    actions   = ["ssm:GetParameter"]
    resources = ["arn:aws:ssm:${var.region}:${data.aws_caller_identity.me.account_id}:parameter${var.anthropic_key_parameter}"]
  }
}

resource "aws_iam_role_policy" "understand" {
  count  = local.understand ? 1 : 0
  name   = "query-understanding"
  role   = aws_iam_role.exec.id
  policy = data.aws_iam_policy_document.understand[0].json
}
