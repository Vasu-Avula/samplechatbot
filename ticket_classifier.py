"""
Support Ticket Classifier & Summarizer
Uses the Anthropic Claude API to classify and summarize customer support tickets.
"""

import os
import json
import anthropic

# ─────────────────────────────────────────────
# 1. SAMPLE DATA — 8 varied support tickets
# ─────────────────────────────────────────────
TICKETS = [
    # Billing issues
    "I was charged twice for my monthly subscription this billing cycle. "
    "My credit card statement shows two identical charges of $29.99 on the same day. "
    "Please refund the duplicate charge immediately.",

    "I cancelled my plan three weeks ago but I'm still being billed every week. "
    "I have the cancellation confirmation email but the charges haven't stopped. "
    "This is the third unauthorized charge since cancellation.",

    # Auth / Login issues
    "I cannot log into my account. When I try to reset my password, "
    "I never receive the reset email even after waiting 30 minutes and checking spam. "
    "I have an important project deadline tomorrow and urgently need access.",

    "My two-factor authentication stopped working after I got a new phone. "
    "I can't receive the SMS codes on my old number anymore and I'm completely locked out.",

    # Bug reports
    "The mobile app crashes every time I try to upload a file larger than 5MB. "
    "This started happening after the update pushed yesterday (version 4.2.1). "
    "I'm on iOS 17 and an iPhone 15. The upload works fine on the desktop.",

    "Your API is returning 500 errors intermittently on the /v2/export endpoint. "
    "It fails roughly 30% of requests. We are a paying enterprise customer and "
    "this is breaking our production pipeline. Error code: ERR_EXPORT_TIMEOUT.",

    # Feature requests
    "It would be really useful if we could export our project data as a CSV file. "
    "Right now the only export option is PDF which doesn't work well with our "
    "internal data analysis tools. Many of my teammates have requested this too.",

    # Other / General
    "Hi, I'm trying to understand the difference between the Pro and Enterprise plans. "
    "Specifically, does the Enterprise plan include SSO and audit logs? "
    "We're a team of 50 and evaluating options before our contract renews next month.",
]

# ─────────────────────────────────────────────
# 2. SYSTEM PROMPT
#    Instructs the model to return strict JSON only,
#    with the exact schema we need.
# ─────────────────────────────────────────────
SYSTEM_PROMPT = """You are a customer support triage assistant.

Your job is to analyze support tickets and return a structured JSON response.

RULES:
- Respond ONLY with a valid JSON object. No preamble, no explanation, no markdown fences.
- Use exactly this schema:
{
  "category": "BILLING" | "AUTH" | "BUG" | "FEATURE_REQUEST" | "OTHER",
  "priority": "high" | "medium" | "low",
  "summary": "<one concise sentence describing the customer's issue>",
  "suggested_action": "<one concise sentence telling the support team what to do>"
}

PRIORITY GUIDELINES:
- high   → Production outages, account lockouts, billing fraud, data loss
- medium → Functional bugs, repeated billing issues, access problems with a workaround
- low    → Feature requests, general questions, cosmetic bugs

Be accurate, concise, and consistent."""


# ─────────────────────────────────────────────
# 3. LLM INTEGRATION
#    Calls Claude and returns a parsed dict.
#    Retries once on invalid JSON.
# ─────────────────────────────────────────────
def classify_ticket(client: anthropic.Anthropic, ticket: str, attempt: int = 1) -> dict:
    """
    Send a single ticket to Claude and return the parsed JSON classification.
    Retries once if the model returns invalid JSON.
    """
    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=512,
            system=SYSTEM_PROMPT,
            messages=[
                {"role": "user", "content": f"Classify this support ticket:\n\n{ticket}"}
            ],
        )

        raw_text = response.content[0].text.strip()

        # Attempt to parse JSON
        try:
            result = json.loads(raw_text)
            return result

        except json.JSONDecodeError:
            # Retry once if JSON is malformed
            if attempt < 2:
                print(f"  [warn] Invalid JSON on attempt {attempt}, retrying...")
                return classify_ticket(client, ticket, attempt=2)
            else:
                # Return a safe fallback after two failed attempts
                print(f"  [error] Could not parse JSON after retry. Raw response:\n{raw_text}")
                return {
                    "category": "OTHER",
                    "priority": "medium",
                    "summary": "Classification failed — manual review required.",
                    "suggested_action": "Review ticket manually.",
                }

    except anthropic.APIConnectionError as e:
        print(f"  [error] Connection error: {e}")
        raise
    except anthropic.AuthenticationError:
        print("  [error] Invalid API key. Check your ANTHROPIC_API_KEY environment variable.")
        raise
    except anthropic.RateLimitError:
        print("  [error] Rate limit hit. Consider adding delays between requests.")
        raise
    except anthropic.APIStatusError as e:
        print(f"  [error] API error {e.status_code}: {e.message}")
        raise


# ─────────────────────────────────────────────
# 4. OUTPUT FORMATTING
#    Prints a clean table to stdout.
# ─────────────────────────────────────────────
# ANSI color codes for priority highlighting
PRIORITY_COLORS = {
    "high":   "\033[91m",  # Red
    "medium": "\033[93m",  # Yellow
    "low":    "\033[92m",  # Green
}
RESET = "\033[0m"
BOLD  = "\033[1m"

def priority_colored(priority: str) -> str:
    color = PRIORITY_COLORS.get(priority.lower(), "")
    return f"{color}{priority:<6}{RESET}"

def print_table(results: list[dict]) -> None:
    """Render all classified tickets as a formatted table."""

    col_widths = {
        "num":      4,
        "preview":  52,
        "category": 16,
        "priority": 14,
        "summary":  50,
    }

    # Header
    header = (
        f"{'#':<{col_widths['num']}} "
        f"{'Ticket Preview':<{col_widths['preview']}} "
        f"{'Category':<{col_widths['category']}} "
        f"{'Priority':<{col_widths['priority']}} "
        f"{'Summary'}"
    )
    separator = "─" * (sum(col_widths.values()) + 10)

    print(f"\n{BOLD}{header}{RESET}")
    print(separator)

    for r in results:
        num      = r["num"]
        preview  = r["preview"]
        category = r["category"]
        priority = r["priority"]
        summary  = r["summary"]

        # Truncate long summaries for table display
        if len(summary) > 60:
            summary = summary[:57] + "..."

        print(
            f"#{num:<{col_widths['num'] - 1}} "
            f"\"{preview}\"  "
            f"{category:<{col_widths['category']}} "
            f"{priority_colored(priority)}  "
            f"{summary}"
        )

    print(separator)
    print(f"  {BOLD}Total tickets processed: {len(results)}{RESET}\n")


# ─────────────────────────────────────────────
# 5. MAIN ENTRYPOINT
# ─────────────────────────────────────────────
def main():
    # Read API key from environment
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY environment variable is not set.\n"
            "Export it with: export ANTHROPIC_API_KEY='your-key-here'"
        )

    # Initialise the Anthropic client
    client = anthropic.Anthropic(api_key=api_key)

    print(f"\n{BOLD}Support Ticket Classifier & Summarizer{RESET}")
    print(f"Model : claude-sonnet-4-20250514")
    print(f"Tickets: {len(TICKETS)}\n")

    results = []

    for i, ticket in enumerate(TICKETS, start=1):
        preview = ticket[:50].replace("\n", " ")
        print(f"  Processing ticket #{i}...", end="", flush=True)

        classification = classify_ticket(client, ticket)

        print(f"  [{classification.get('category', '?')} / {classification.get('priority', '?')}]")

        results.append({
            "num":      i,
            "preview":  preview,
            "category": classification.get("category", "OTHER"),
            "priority": classification.get("priority", "medium"),
            "summary":  classification.get("summary", "N/A"),
            "suggested_action": classification.get("suggested_action", "N/A"),
        })

    # Print the formatted results table
    print_table(results)

    # Also print suggested actions as a follow-up block
    print(f"{BOLD}Suggested Actions:{RESET}")
    for r in results:
        print(f"  #{r['num']} → {r['suggested_action']}")
    print()


if __name__ == "__main__":
    main()
