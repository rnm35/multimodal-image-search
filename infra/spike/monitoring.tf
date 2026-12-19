# Monitoring: a CloudWatch dashboard, alarms sent to an email address, metrics read from the
# app's JSON log lines (Claude spend, fallbacks, server errors), and a monthly AWS budget.
#
# Alerts and the budget need an address: -var alert_email=you@example.com (it is never
# committed). Without one, the dashboard, metrics and alarms are still created and the alarms
# show in the console, but nothing is sent.

variable "alert_email" {
  description = "Where alarms and budget warnings go; empty for none"
  type        = string
  default     = ""
  sensitive   = true
}

variable "monthly_budget_usd" {
  description = "AWS spend per month that triggers a warning (at 80% actual and 100% forecast)"
  type        = number
  default     = 10
}

locals {
  monitoring  = var.image_tag != ""
  alerts      = var.alert_email != ""
  metrics_ns  = var.project
  api_logs    = aws_cloudwatch_log_group.api.name
  alarm_topic = local.alerts ? [aws_sns_topic.alerts[0].arn] : []
  # Each Claude feature logs one JSON record per request with its cost (see docs/llm-features.md).
  claude_events = {
    understand = "query_understanding"
    agent      = "search_agent"
    ask        = "collection_qa"
  }
}

resource "aws_sns_topic" "alerts" {
  count = local.alerts ? 1 : 0
  name  = "${var.project}-alerts"
}

resource "aws_sns_topic_subscription" "email" {
  count     = local.alerts ? 1 : 0
  topic_arn = aws_sns_topic.alerts[0].arn
  protocol  = "email" # AWS emails a confirmation link first
  endpoint  = var.alert_email
}

# Metrics from the logs --------------------------------------------------------------------

resource "aws_cloudwatch_log_metric_filter" "claude_cost" {
  for_each       = local.monitoring ? local.claude_events : {}
  name           = "${var.project}-claude-cost-${each.key}"
  log_group_name = local.api_logs
  pattern        = "{ $.event = \"${each.value}\" }"
  metric_transformation {
    name       = "ClaudeCostUSD"
    namespace  = local.metrics_ns
    value      = "$.cost_usd"
    unit       = "None"
    dimensions = { Feature = "$.event" }
  }
}

resource "aws_cloudwatch_log_metric_filter" "claude_fallback" {
  for_each       = local.monitoring ? local.claude_events : {}
  name           = "${var.project}-claude-fallback-${each.key}"
  log_group_name = local.api_logs
  pattern        = "{ ($.event = \"${each.value}\") && ($.source = \"fallback\") }"
  metric_transformation {
    name       = "ClaudeFallbacks"
    namespace  = local.metrics_ns
    value      = "1"
    unit       = "Count"
    dimensions = { Feature = "$.event" }
  }
}

resource "aws_cloudwatch_log_metric_filter" "server_errors" {
  count          = local.monitoring ? 1 : 0
  name           = "${var.project}-server-errors"
  log_group_name = local.api_logs
  pattern        = "{ ($.event = \"request\") && ($.status >= 500) }"
  metric_transformation {
    name          = "ServerErrors"
    namespace     = local.metrics_ns
    value         = "1"
    default_value = "0"
    unit          = "Count"
  }
}

resource "aws_cloudwatch_log_metric_filter" "request_ms" {
  count          = local.monitoring ? 1 : 0
  name           = "${var.project}-request-ms"
  log_group_name = local.api_logs
  pattern        = "{ ($.event = \"request\") && ($.path = \"/api/v1/search/*\") }"
  metric_transformation {
    name      = "SearchMs"
    namespace = local.metrics_ns
    value     = "$.ms"
    unit      = "Milliseconds"
  }
}

# Alarms -------------------------------------------------------------------------------

resource "aws_cloudwatch_metric_alarm" "server_errors" {
  count               = local.monitoring ? 1 : 0
  alarm_name          = "${var.project}-server-errors"
  alarm_description   = "The API answered with 5xx errors (from its request log)"
  namespace           = local.metrics_ns
  metric_name         = "ServerErrors"
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 5
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_topic
  ok_actions          = local.alarm_topic
}

resource "aws_cloudwatch_metric_alarm" "function_errors" {
  for_each            = local.monitoring ? toset(concat(["${var.project}-api"], local.shard_names)) : toset([])
  alarm_name          = "${each.key}-errors"
  alarm_description   = "Invocations of ${each.key} failed (crashes and timeouts, not 4xx answers)"
  namespace           = "AWS/Lambda"
  metric_name         = "Errors"
  dimensions          = { FunctionName = each.key }
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 3
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_topic
  ok_actions          = local.alarm_topic
}

resource "aws_cloudwatch_metric_alarm" "throttles" {
  count               = local.monitoring ? 1 : 0
  alarm_name          = "${var.project}-api-throttles"
  alarm_description   = "Requests were refused for lack of Lambda concurrency"
  namespace           = "AWS/Lambda"
  metric_name         = "Throttles"
  dimensions          = { FunctionName = "${var.project}-api" }
  statistic           = "Sum"
  period              = 300
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_topic
}

resource "aws_cloudwatch_metric_alarm" "claude_spend" {
  count             = local.monitoring && local.understand ? 1 : 0
  alarm_name        = "${var.project}-claude-spend"
  alarm_description = "Claude spend today passed 80% of the daily cap; the cap stops it at 100%"
  # All features together (alarms cannot use SEARCH, so each series is named).
  dynamic "metric_query" {
    for_each = local.claude_events
    content {
      id = metric_query.key
      metric {
        namespace   = local.metrics_ns
        metric_name = "ClaudeCostUSD"
        dimensions  = { Feature = metric_query.value }
        stat        = "Sum"
        period      = 86400
      }
    }
  }
  metric_query {
    id          = "total"
    expression  = "SUM([${join(", ", keys(local.claude_events))}])"
    label       = "Claude spend (USD per day)"
    return_data = true
  }
  evaluation_periods  = 1
  threshold           = 0.8 * var.understand_daily_limit_usd
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = local.alarm_topic
}

# The AWS bill -------------------------------------------------------------------------

# The whole account: it holds only this project (a tag filter would need the project tag
# activated for cost allocation first).
resource "aws_budgets_budget" "monthly" {
  count        = local.alerts ? 1 : 0
  name         = "${var.project}-monthly"
  budget_type  = "COST"
  limit_amount = tostring(var.monthly_budget_usd)
  limit_unit   = "USD"
  time_unit    = "MONTHLY"
  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 80
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = [var.alert_email]
  }
  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 100
    threshold_type             = "PERCENTAGE"
    notification_type          = "FORECASTED"
    subscriber_email_addresses = [var.alert_email]
  }
}

# Dashboard ----------------------------------------------------------------------------

resource "aws_cloudwatch_dashboard" "main" {
  count          = local.monitoring ? 1 : 0
  dashboard_name = var.project
  dashboard_body = jsonencode({
    widgets = [
      {
        type = "metric", x = 0, y = 0, width = 12, height = 6
        properties = {
          title   = "Requests to the router"
          region  = var.region
          stat    = "Sum"
          period  = 300
          metrics = [["AWS/Lambda", "Invocations", "FunctionName", "${var.project}-api"]]
        }
      },
      {
        type = "metric", x = 12, y = 0, width = 12, height = 6
        properties = {
          title  = "Search time inside the app (ms)"
          region = var.region
          period = 300
          metrics = [
            [local.metrics_ns, "SearchMs", { stat = "p50", label = "median" }],
            [local.metrics_ns, "SearchMs", { stat = "p95", label = "p95" }],
          ]
        }
      },
      {
        type = "metric", x = 0, y = 6, width = 12, height = 6
        properties = {
          title  = "Lambda duration, p95 (ms)"
          region = var.region
          stat   = "p95"
          period = 300
          metrics = [
            for name in concat(["${var.project}-api"], local.shard_names) :
            ["AWS/Lambda", "Duration", "FunctionName", name]
          ]
        }
      },
      {
        type = "metric", x = 12, y = 6, width = 12, height = 6
        properties = {
          title  = "Errors"
          region = var.region
          stat   = "Sum"
          period = 300
          metrics = [
            [local.metrics_ns, "ServerErrors", { label = "5xx answers" }],
            ["AWS/Lambda", "Errors", "FunctionName", "${var.project}-api", { label = "router failures" }],
            ["AWS/Lambda", "Throttles", "FunctionName", "${var.project}-api", { label = "throttled" }],
          ]
        }
      },
      {
        type = "metric", x = 0, y = 12, width = 12, height = 6
        properties = {
          title  = "Claude spend per day (USD)"
          region = var.region
          period = 86400
          stat   = "Sum"
          metrics = [
            for event in values(local.claude_events) :
            [local.metrics_ns, "ClaudeCostUSD", "Feature", event]
          ]
          annotations = {
            horizontal = [{ label = "daily cap", value = var.understand_daily_limit_usd }]
          }
        }
      },
      {
        type = "metric", x = 12, y = 12, width = 12, height = 6
        properties = {
          title  = "Claude fallbacks to plain search"
          region = var.region
          period = 3600
          stat   = "Sum"
          metrics = [
            for event in values(local.claude_events) :
            [local.metrics_ns, "ClaudeFallbacks", "Feature", event]
          ]
        }
      },
    ]
  })
}
