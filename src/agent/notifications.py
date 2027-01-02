"""Unified notification system for agent workflows.

Supports multiple notification channels:
- Email (SMTP)
- Webhooks (Slack/Discord compatible)
"""

import logging
import smtplib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from enum import Enum
from typing import Any

from .config import agent_settings

logger = logging.getLogger(__name__)


class NotificationType(Enum):
    """Types of notifications."""

    WORKFLOW_COMPLETE = "workflow_complete"
    WORKFLOW_FAILED = "workflow_failed"
    LABELING_SUMMARY = "labeling_summary"
    DRIFT_DETECTED = "drift_detected"
    CHECK_FAILED = "check_failed"
    HIGH_ERROR_RATE = "high_error_rate"
    DAILY_REPORT = "daily_report"


@dataclass
class Notification:
    """Represents a notification to be sent."""

    notification_type: NotificationType
    subject: str
    message: str
    details: dict[str, Any] | None = None
    severity: str = "info"  # info, warning, error
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "type": self.notification_type.value,
            "subject": self.subject,
            "message": self.message,
            "details": self.details,
            "severity": self.severity,
            "timestamp": self.timestamp.isoformat(),
        }


class EmailNotifier:
    """Send notifications via email."""

    def __init__(
        self,
        smtp_host: str | None = None,
        smtp_port: int | None = None,
        sender: str | None = None,
        recipient: str | None = None,
        password: str | None = None,
    ):
        """Initialize email notifier.

        Args:
            smtp_host: SMTP server host
            smtp_port: SMTP server port
            sender: Sender email address
            recipient: Recipient email address
            password: SMTP password or app password for authentication
        """
        self.smtp_host = smtp_host or agent_settings.smtp_host
        self.smtp_port = smtp_port or agent_settings.smtp_port
        self.sender = sender or agent_settings.email_sender
        self.recipient = recipient or agent_settings.email_recipient
        self.password = password or agent_settings.smtp_password
        self.enabled = agent_settings.email_enabled and self.recipient is not None

    def send(self, notification: Notification) -> bool:
        """Send email notification.

        Args:
            notification: Notification to send

        Returns:
            True if sent successfully, False otherwise
        """
        if not self.enabled:
            logger.debug(f"Email disabled, skipping: {notification.subject}")
            return False

        if not self.sender or not self.recipient:
            logger.warning("Email sender or recipient not configured")
            return False

        try:
            msg = self._format_email(notification)

            with smtplib.SMTP(self.smtp_host, self.smtp_port) as server:
                # Use TLS for secure connection
                server.starttls()

                # Authenticate if password is provided
                if self.password:
                    server.login(self.sender, self.password)

                server.sendmail(self.sender, self.recipient, msg.as_string())

            logger.info(f"Email sent: {notification.subject}")
            return True

        except smtplib.SMTPAuthenticationError as e:
            logger.error(f"SMTP authentication failed: {e}")
            logger.error("For Gmail, use an App Password (not your regular password)")
            return False
        except smtplib.SMTPException as e:
            logger.error(f"Failed to send email: {e}")
            return False
        except Exception as e:
            logger.error(f"Email error: {e}")
            return False

    def _format_email(self, notification: Notification) -> MIMEMultipart:
        """Format notification as email message."""
        msg = MIMEMultipart("alternative")
        msg["Subject"] = f"[ESG Agent] {notification.subject}"
        msg["From"] = self.sender
        msg["To"] = self.recipient

        # Plain text version
        text_content = self._format_text(notification)
        msg.attach(MIMEText(text_content, "plain"))

        # HTML version
        html_content = self._format_html(notification)
        msg.attach(MIMEText(html_content, "html"))

        return msg

    def _format_text(self, notification: Notification) -> str:
        """Format notification as plain text."""
        lines = [
            f"ESG Agent Notification: {notification.notification_type.value}",
            "",
            notification.message,
            "",
            f"Timestamp: {notification.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')}",
            f"Severity: {notification.severity}",
        ]

        if notification.details:
            lines.append("")
            lines.append("Details:")
            lines.append("-" * 40)
            for key, value in notification.details.items():
                if isinstance(value, float):
                    lines.append(f"  {key}: {value:.4f}")
                elif isinstance(value, dict):
                    lines.append(f"  {key}:")
                    for k, v in value.items():
                        lines.append(f"    {k}: {v}")
                else:
                    lines.append(f"  {key}: {value}")

        return "\n".join(lines)

    def _format_html(self, notification: Notification) -> str:
        """Format notification as HTML."""
        severity_colors = {
            "info": "#28a745",
            "warning": "#ffc107",
            "error": "#dc3545",
        }
        color = severity_colors.get(notification.severity, "#6c757d")

        details_html = ""
        if notification.details:
            rows = []
            for key, value in notification.details.items():
                if isinstance(value, float):
                    display = f"{value:.4f}"
                elif isinstance(value, dict):
                    display = "<br>".join(f"{k}: {v}" for k, v in value.items())
                else:
                    display = str(value)
                rows.append(f"<tr><td><strong>{key}</strong></td><td>{display}</td></tr>")
            details_html = f"""
            <h3>Details</h3>
            <table style="border-collapse: collapse; width: 100%;">
                {"".join(rows)}
            </table>
            """

        return f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .header {{ background-color: {color}; color: white; padding: 15px; border-radius: 5px; }}
                .content {{ padding: 20px; background-color: #f8f9fa; border-radius: 5px; margin-top: 10px; }}
                table {{ width: 100%; }}
                td {{ padding: 8px; border-bottom: 1px solid #ddd; }}
                .footer {{ color: #6c757d; font-size: 12px; margin-top: 20px; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h2>ESG Agent: {notification.notification_type.value.replace('_', ' ').title()}</h2>
            </div>
            <div class="content">
                <p>{notification.message.replace(chr(10), "<br>" + chr(10))}</p>
                {details_html}
            </div>
            <div class="footer">
                <p>Timestamp: {notification.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')}</p>
            </div>
        </body>
        </html>
        """


class ResendNotifier:
    """Send notifications via Resend API (recommended for email)."""

    def __init__(
        self,
        api_key: str | None = None,
        sender: str | None = None,
        recipient: str | None = None,
    ):
        """Initialize Resend notifier.

        Args:
            api_key: Resend API key
            sender: Sender email address (or use Resend's test sender)
            recipient: Recipient email address
        """
        self.api_key = api_key or agent_settings.resend_api_key
        self.sender = sender or agent_settings.email_sender or "ESG Agent <onboarding@resend.dev>"
        self.recipient = recipient or agent_settings.email_recipient
        self.enabled = (
            agent_settings.email_enabled
            and self.api_key is not None
            and self.recipient is not None
        )

    def send(self, notification: Notification) -> bool:
        """Send email notification via Resend.

        Args:
            notification: Notification to send

        Returns:
            True if sent successfully, False otherwise
        """
        if not self.enabled:
            logger.debug(f"Resend disabled, skipping: {notification.subject}")
            return False

        if not self.recipient:
            logger.warning("Email recipient not configured")
            return False

        try:
            import resend

            resend.api_key = self.api_key

            response = resend.Emails.send({
                "from": self.sender,
                "to": [self.recipient],
                "subject": f"[ESG Agent] {notification.subject}",
                "html": self._format_html(notification),
                "text": self._format_text(notification),
            })

            logger.info(f"Email sent via Resend: {notification.subject} (id: {response.get('id', 'unknown')})")
            return True

        except Exception as e:
            logger.error(f"Failed to send email via Resend: {e}")
            return False

    def _format_text(self, notification: Notification) -> str:
        """Format notification as plain text."""
        lines = [
            f"ESG Agent Notification: {notification.notification_type.value}",
            "",
            notification.message,
            "",
            f"Timestamp: {notification.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')}",
            f"Severity: {notification.severity}",
        ]

        if notification.details:
            lines.append("")
            lines.append("Details:")
            lines.append("-" * 40)
            for key, value in notification.details.items():
                if isinstance(value, float):
                    lines.append(f"  {key}: {value:.4f}")
                elif isinstance(value, dict):
                    lines.append(f"  {key}:")
                    for k, v in value.items():
                        lines.append(f"    {k}: {v}")
                else:
                    lines.append(f"  {key}: {value}")

        return "\n".join(lines)

    def _format_html(self, notification: Notification) -> str:
        """Format notification as HTML."""
        severity_colors = {
            "info": "#28a745",
            "warning": "#ffc107",
            "error": "#dc3545",
        }
        color = severity_colors.get(notification.severity, "#6c757d")

        details_html = ""
        if notification.details:
            rows = []
            for key, value in notification.details.items():
                if isinstance(value, float):
                    display = f"{value:.4f}"
                elif isinstance(value, dict):
                    display = "<br>".join(f"{k}: {v}" for k, v in value.items())
                else:
                    display = str(value)
                rows.append(f"<tr><td><strong>{key}</strong></td><td>{display}</td></tr>")
            details_html = f"""
            <h3>Details</h3>
            <table style="border-collapse: collapse; width: 100%;">
                {"".join(rows)}
            </table>
            """

        return f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .header {{ background-color: {color}; color: white; padding: 15px; border-radius: 5px; }}
                .content {{ padding: 20px; background-color: #f8f9fa; border-radius: 5px; margin-top: 10px; }}
                table {{ width: 100%; }}
                td {{ padding: 8px; border-bottom: 1px solid #ddd; }}
                .footer {{ color: #6c757d; font-size: 12px; margin-top: 20px; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h2>ESG Agent: {notification.notification_type.value.replace('_', ' ').title()}</h2>
            </div>
            <div class="content">
                <p>{notification.message.replace(chr(10), "<br>" + chr(10))}</p>
                {details_html}
            </div>
            <div class="footer">
                <p>Timestamp: {notification.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')}</p>
            </div>
        </body>
        </html>
        """


class WebhookNotifier:
    """Send notifications via webhook (Slack/Discord compatible)."""

    def __init__(self, webhook_url: str | None = None):
        """Initialize webhook notifier.

        Args:
            webhook_url: Webhook URL. Uses ALERT_WEBHOOK_URL if not provided.
        """
        # Import here to avoid circular dependency
        from src.mlops.config import mlops_settings

        self.webhook_url = webhook_url or mlops_settings.alert_webhook_url
        self.enabled = self.webhook_url is not None

    def send(self, notification: Notification) -> bool:
        """Send webhook notification.

        Args:
            notification: Notification to send

        Returns:
            True if sent successfully, False otherwise
        """
        if not self.enabled:
            logger.debug(f"Webhook disabled, skipping: {notification.subject}")
            return False

        try:
            import httpx

            payload = self._format_payload(notification)

            with httpx.Client(timeout=10.0) as client:
                response = client.post(
                    self.webhook_url,
                    json=payload,
                    headers={"Content-Type": "application/json"},
                )
                response.raise_for_status()

            logger.info(f"Webhook sent: {notification.subject}")
            return True

        except Exception as e:
            logger.error(f"Failed to send webhook: {e}")
            return False

    def _format_payload(self, notification: Notification) -> dict[str, Any]:
        """Format notification as Slack-compatible webhook payload."""
        emoji_map = {
            "info": ":information_source:",
            "warning": ":warning:",
            "error": ":x:",
        }
        emoji = emoji_map.get(notification.severity, ":bell:")

        color_map = {
            "info": "#28a745",
            "warning": "#ffc107",
            "error": "#dc3545",
        }
        color = color_map.get(notification.severity, "#6c757d")

        fields = []
        if notification.details:
            for key, value in notification.details.items():
                if isinstance(value, float):
                    display = f"{value:.4f}"
                elif isinstance(value, dict):
                    display = ", ".join(f"{k}: {v}" for k, v in value.items())
                else:
                    display = str(value)
                fields.append({
                    "title": key.replace("_", " ").title(),
                    "value": display,
                    "short": len(str(display)) < 30,
                })

        return {
            "attachments": [
                {
                    "color": color,
                    "blocks": [
                        {
                            "type": "header",
                            "text": {
                                "type": "plain_text",
                                "text": f"{emoji} {notification.subject}",
                                "emoji": True,
                            },
                        },
                        {
                            "type": "section",
                            "text": {
                                "type": "mrkdwn",
                                "text": notification.message,
                            },
                        },
                        {
                            "type": "context",
                            "elements": [
                                {
                                    "type": "mrkdwn",
                                    "text": f"{notification.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')}",
                                },
                            ],
                        },
                    ],
                    "fields": fields if fields else None,
                },
            ],
        }


class NotificationManager:
    """Manages sending notifications through multiple channels."""

    def __init__(self):
        """Initialize notification manager with configured channels.

        Prefers Resend API for email when RESEND_API_KEY is set,
        falls back to SMTP if only SMTP settings are configured.
        """
        # Use Resend if API key is configured, otherwise fall back to SMTP
        if agent_settings.resend_api_key:
            self.email_notifier = ResendNotifier()
        else:
            self.email_notifier = EmailNotifier()
        self.webhook_notifier = WebhookNotifier()

    def send(
        self,
        notification: Notification,
        channels: list[str] | None = None,
    ) -> dict[str, bool]:
        """Send notification through specified channels.

        Args:
            notification: Notification to send
            channels: List of channels ('email', 'webhook'). If None, uses all enabled.

        Returns:
            Dict mapping channel name to success status
        """
        results = {}

        if channels is None:
            channels = []
            if self.email_notifier.enabled:
                channels.append("email")
            if self.webhook_notifier.enabled:
                channels.append("webhook")

        if not channels:
            logger.info("No notification channels enabled, logging to console")
            self._log_notification(notification)
            return {"console": True}

        if "email" in channels:
            results["email"] = self.email_notifier.send(notification)

        if "webhook" in channels:
            results["webhook"] = self.webhook_notifier.send(notification)

        return results

    def _log_notification(self, notification: Notification) -> None:
        """Log notification to console when no channels enabled."""
        print(f"\n{'=' * 60}")
        print(f"NOTIFICATION: {notification.subject}")
        print(f"{'=' * 60}")
        print(f"Type: {notification.notification_type.value}")
        print(f"Severity: {notification.severity}")
        print(f"Timestamp: {notification.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')}")
        print(f"\n{notification.message}")

        if notification.details:
            print(f"\nDetails:")
            for key, value in notification.details.items():
                if isinstance(value, float):
                    print(f"  {key}: {value:.4f}")
                elif isinstance(value, dict):
                    print(f"  {key}:")
                    for k, v in value.items():
                        print(f"    {k}: {v}")
                else:
                    print(f"  {key}: {value}")

        print(f"{'=' * 60}\n")


# Convenience functions


def send_workflow_notification(
    workflow_name: str,
    status: str,
    summary: dict[str, Any] | None = None,
    error: str | None = None,
) -> dict[str, bool]:
    """Send workflow completion/failure notification.

    Args:
        workflow_name: Name of the workflow
        status: Workflow status (completed, failed)
        summary: Optional summary data
        error: Optional error message

    Returns:
        Dict of channel results
    """
    if status == "completed":
        notification_type = NotificationType.WORKFLOW_COMPLETE
        severity = "info"
        subject = f"Workflow Complete: {workflow_name}"
        message = f"The {workflow_name} workflow completed successfully."
    else:
        notification_type = NotificationType.WORKFLOW_FAILED
        severity = "error"
        subject = f"Workflow Failed: {workflow_name}"
        message = f"The {workflow_name} workflow failed: {error or 'Unknown error'}"

    notification = Notification(
        notification_type=notification_type,
        subject=subject,
        message=message,
        details=summary,
        severity=severity,
    )

    manager = NotificationManager()
    return manager.send(notification)


def format_rate(value: float | None) -> str:
    """A rate as a percentage, or "unknown" when there is none: never 0% for missing data (#74)."""
    return "unknown" if value is None else f"{value:.1%}"


def send_labeling_summary(
    articles_processed: int,
    articles_labeled: int,
    false_positives: int,
    articles_failed: int,
    estimated_cost: float | None = None,
    additional_details: dict[str, Any] | None = None,
    failure: str | None = None,
    error_rate: float | None = None,
) -> dict[str, bool]:
    """Send daily labeling summary notification.

    Args:
        articles_processed: The pipeline's articles_processed: every article that returned a
            result, including ones that returned a failure, but not one whose processing raised
        articles_labeled: Articles with ESG labels
        false_positives: False positive count
        articles_failed: Articles that errored, each counted once across retries
        estimated_cost: Estimated LLM cost in USD
        additional_details: Additional details to include
        failure: Why the run failed, when it did (#77). The subject then says the run
            failed, so a failed run does not read as a routine summary.
        error_rate: The caller's error rate over attempted articles; None when unknown,
            rendered "unknown", not 0%

    Returns:
        Dict of channel results
    """
    if failure:
        severity = "error"
    elif error_rate is not None and error_rate > 0.1:
        severity = "warning"
    else:
        severity = "info"

    details = {
        "articles_processed": articles_processed,
        "articles_labeled": articles_labeled,
        "false_positives": false_positives,
        "articles_failed": articles_failed,
        "error_rate": format_rate(error_rate),
    }
    if failure:
        details["failure"] = failure

    if estimated_cost is not None:
        details["estimated_cost"] = f"${estimated_cost:.4f}"

    if additional_details:
        details.update(additional_details)

    notification = Notification(
        notification_type=NotificationType.LABELING_SUMMARY,
        subject="Daily Labeling FAILED" if failure else "Daily Labeling Summary",
        message=(f"{failure}. " if failure else "")
        + f"Processed {articles_processed} articles: {articles_labeled} labeled, {false_positives} FP, {articles_failed} failed",
        details=details,
        severity=severity,
    )

    manager = NotificationManager()
    return manager.send(notification)


def send_check_failure_notification(
    check_name: str,
    reason: str,
    details: dict[str, Any] | None = None,
) -> dict[str, bool]:
    """Send notification that a scheduled check produced no verdict.

    It reports that there is no result -- the case that produced no notification
    at all, because a failed check looked identical to a clean one (issue #71).
    A drift *result* sends no notification: drift is report-only (#140, D025).

    Args:
        check_name: Which check could not complete (e.g. "FP drift")
        reason: Why no verdict was produced
        details: Additional details

    Returns:
        Dict of channel results
    """
    notification = Notification(
        notification_type=NotificationType.CHECK_FAILED,
        subject=f"Check Failed: {check_name}",
        message=(
            f"The {check_name} check did not produce a verdict: {reason}. "
            f"This is NOT a healthy result - its subject is currently unmonitored."
        ),
        details={
            "check": check_name,
            "reason": reason,
            **(details or {}),
        },
        severity="error",
    )

    manager = NotificationManager()
    return manager.send(notification)


def delivered(result: dict[str, bool]) -> bool:
    """Did a notification reach a real channel?

    `NotificationManager.send()` returns `{"console": True}` when NO channel is
    enabled, which is the documented default. Counting that as delivery records
    an alert as sent when it reached nobody but the agent log -- which is
    exactly where #71 says nobody was looking. "console" is a fallback, not a
    channel.

    `drift_monitoring` carries its own private copy of this predicate, added in
    #71 before there was a shared home for it. This is the shared home; that
    copy is left alone deliberately rather than refactored under an unrelated
    issue.
    """
    return any(value for channel, value in result.items() if channel != "console")


def send_stale_workflow_notification(
    workflow_name: str,
    reason: str,
    details: dict[str, Any] | None = None,
) -> dict[str, bool]:
    """Send notification that a scheduled workflow has stopped producing runs.

    Nothing else in the system detects this -- a job that never runs writes no
    archive for a counter to read (#76).

    **It carries `NotificationType.CHECK_FAILED`, the same member
    `send_check_failure_notification` uses**, and the two differ only in subject
    and message text. They report genuinely different things: that one is a
    check which ran and reached no verdict, this one is a verdict that *was*
    reached -- the workflow is not running. That difference is currently
    readable by a human and not by a program. No `WORKFLOW_STALLED` member is
    added because nothing dispatches on the type; add one when something needs
    to tell them apart programmatically, and not before.

    Args:
        workflow_name: The workflow that has gone quiet.
        reason: Why it is considered stale, in terms the operator can act on.
        details: Additional details.

    Returns:
        Dict of channel results.
    """
    notification = Notification(
        notification_type=NotificationType.CHECK_FAILED,
        subject=f"Workflow Stalled: {workflow_name}",
        message=(
            f"The {workflow_name} workflow has not produced a run when one was "
            f"expected: {reason}. Its work is not being done, and nothing else "
            f"reports on it."
        ),
        details={
            "workflow": workflow_name,
            "reason": reason,
            **(details or {}),
        },
        severity="error",
    )

    manager = NotificationManager()
    return manager.send(notification)


def send_consecutive_failure_notification(
    workflow_name: str,
    consecutive_failures: int,
    threshold: int,
    details: dict[str, Any] | None = None,
) -> dict[str, bool]:
    """Send notification that a workflow has failed N runs in a row.

    The forward detector the epic still lacked. `send_stale_workflow_notification`
    reports a job that stopped *running*; this one reports a job that keeps
    running and keeps failing -- the shape that hides behind a green light,
    because every individual run is correctly archived as failed and nobody
    reads archives (#75).

    **It carries `NotificationType.CHECK_FAILED`**, as both of its siblings do,
    on the precedent `send_stale_workflow_notification` states: nothing
    dispatches on the notification type, so no member is added until something
    needs to tell them apart programmatically. The three are distinguished by
    subject and message, which is readable by a human and not by a program.

    Args:
        workflow_name: The workflow that keeps failing.
        consecutive_failures: How many of its newest runs failed in a row.
        threshold: The configured N this crossed, so the operator can see what
            was being asked rather than inferring it from the count.
        details: Additional details.

    Returns:
        Dict of channel results.
    """
    notification = Notification(
        notification_type=NotificationType.CHECK_FAILED,
        subject=f"Workflow Failing Repeatedly: {workflow_name}",
        message=(
            f"The {workflow_name} workflow has failed its last "
            f"{consecutive_failures} runs in a row (escalation threshold: "
            f"{threshold}). Its work has not been done since the streak began."
        ),
        details={
            "workflow": workflow_name,
            "consecutive_failures": consecutive_failures,
            "threshold": threshold,
            **(details or {}),
        },
        severity="error",
    )

    manager = NotificationManager()
    return manager.send(notification)


def send_source_health_notification(
    source: str,
    conditions: list[str],
    description: str,
    observed: dict[str, Any],
    thresholds: dict[str, Any],
) -> dict[str, bool]:
    """Send notification that a collection source is degrading (#396, D082).

    The collection crons are not agent workflows, so no liveness or
    failure-streak alert reaches them; this is the one that does. It carries
    `NotificationType.CHECK_FAILED`, as its three siblings do, on the precedent
    `send_stale_workflow_notification` states.

    It never carries a run's `error_message`: the check does not read it, and an
    older row's message could quote a URL with a credential in it (#400, #402).

    Args:
        source: The collection source, as `collection_runs.source` names it.
        conditions: The conditions that fired (`source_health.CONDITIONS`).
        description: One line naming each condition and what it observed.
        observed: The observed values, by condition.
        thresholds: The settings the conditions were judged against.

    Returns:
        Dict of channel results.
    """
    notification = Notification(
        notification_type=NotificationType.CHECK_FAILED,
        subject=f"Collection Source Degrading: {source}",
        message=(
            f"The {source} collection source is degrading: {description}. "
            f"Check its cron log and the source itself; the digest reads what it collects."
        ),
        details={
            "source": source,
            "conditions": list(conditions),
            "observed": observed,
            "thresholds": thresholds,
        },
        severity="error",
    )

    manager = NotificationManager()
    return manager.send(notification)
