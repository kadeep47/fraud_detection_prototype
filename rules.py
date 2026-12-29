"""Rule-based fraud checks for incoming COD orders."""

# Known disposable email domains for quick lookup.
DISPOSABLE_DOMAINS = frozenset({"tempmail.com", "fakeemail.com", "disposable.com"})

# Allowed phone length range (India-focused prototype: 9 to 11 digits).
MIN_PHONE_LENGTH = 9
MAX_PHONE_LENGTH = 11


def is_address_mismatch(billing_address: str, shipping_address: str) -> bool:
    """Return True when billing and shipping addresses are not identical."""
    return billing_address != shipping_address


def is_suspicious_email(email: str) -> bool:
    """Return True when the email's domain is in DISPOSABLE_DOMAINS."""
    if "@" not in email:
        return False
    domain = email.strip().rsplit("@", 1)[1].lower()
    return domain in DISPOSABLE_DOMAINS


def is_suspicious_phone(phone: str) -> bool:
    """Return True for invalid-length, repetitive, or common fake phone patterns."""
    phone = phone.strip()
    if len(phone) < MIN_PHONE_LENGTH or len(phone) > MAX_PHONE_LENGTH:
        return True
    if phone.count(phone[0]) == len(phone):
        return True
    if phone.startswith(("000", "999")):
        return True
    if phone.endswith(("0000", "1111")):
        return True
    return False


def apply_rules(order: dict, seen_ips: set) -> dict:
    """Apply all fraud rules to an order without mutating seen_ips."""
    return {
        "mismatch": is_address_mismatch(
            order.get("billing_address", ""),
            order.get("shipping_address", ""),
        ),
        "suspicious_email": is_suspicious_email(order.get("email", "")),
        "suspicious_phone": is_suspicious_phone(order.get("phone", "")),
        "repeated_ip": order.get("ip_address", "") in seen_ips,
    }
