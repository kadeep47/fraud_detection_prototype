"""Unit tests for rule-based fraud checks in rules.py."""

import unittest

from rules import (
    DISPOSABLE_DOMAINS,
    apply_rules,
    is_address_mismatch,
    is_suspicious_email,
    is_suspicious_phone,
)


class TestAddressMismatch(unittest.TestCase):
    def test_identical_addresses_are_not_mismatched(self):
        addr = "1 Green Street, CityX, 560001"
        self.assertFalse(is_address_mismatch(addr, addr))

    def test_different_addresses_are_mismatched(self):
        self.assertTrue(
            is_address_mismatch(
                "1 Green Street, CityX, 560001",
                "1 High Street, CityY, 110001",
            )
        )


class TestSuspiciousEmail(unittest.TestCase):
    def test_disposable_domains_are_flagged(self):
        for domain in DISPOSABLE_DOMAINS:
            with self.subTest(domain=domain):
                self.assertTrue(is_suspicious_email(f"user@{domain}"))

    def test_domain_check_is_case_insensitive_and_trims_whitespace(self):
        self.assertTrue(is_suspicious_email("  User@TempMail.COM  "))

    def test_normal_domain_is_not_flagged(self):
        self.assertFalse(is_suspicious_email("alice@gmail.com"))

    def test_invalid_email_without_at_returns_false(self):
        self.assertFalse(is_suspicious_email("not-an-email"))
        self.assertFalse(is_suspicious_email(""))

    def test_email_with_multiple_at_uses_final_domain(self):
        self.assertTrue(is_suspicious_email("a@b@tempmail.com"))


class TestSuspiciousPhone(unittest.TestCase):
    def test_valid_10_digit_phone_is_not_flagged(self):
        self.assertFalse(is_suspicious_phone("9876543210"))

    def test_too_short_phone_is_flagged(self):
        self.assertTrue(is_suspicious_phone("12345"))

    def test_too_long_phone_is_flagged(self):
        self.assertTrue(is_suspicious_phone("123456789012"))

    def test_empty_phone_is_flagged_without_crashing(self):
        self.assertTrue(is_suspicious_phone(""))

    def test_all_identical_digits_is_flagged(self):
        self.assertTrue(is_suspicious_phone("2222222222"))

    def test_known_suspicious_prefixes_and_suffixes(self):
        self.assertTrue(is_suspicious_phone("0001234567"))
        self.assertTrue(is_suspicious_phone("9991234567"))
        self.assertTrue(is_suspicious_phone("9876540000"))
        self.assertTrue(is_suspicious_phone("9876541111"))


class TestApplyRules(unittest.TestCase):
    def test_apply_rules_flags_and_does_not_mutate_seen_ips(self):
        seen_ips = {"1.2.3.4"}
        order = {
            "billing_address": "1 A St",
            "shipping_address": "2 B St",
            "email": "test@tempmail.com",
            "phone": "9991234567",
            "ip_address": "1.2.3.4",
        }
        flags = apply_rules(order, seen_ips)
        self.assertEqual(
            flags,
            {
                "mismatch": True,
                "suspicious_email": True,
                "suspicious_phone": True,
                "repeated_ip": True,
            },
        )
        self.assertEqual(seen_ips, {"1.2.3.4"})

    def test_clean_order_with_unseen_ip_has_no_flags(self):
        seen_ips = {"1.2.3.4"}
        order = {
            "billing_address": "1 A St",
            "shipping_address": "1 A St",
            "email": "alice@gmail.com",
            "phone": "9876543210",
            "ip_address": "5.6.7.8",
        }
        flags = apply_rules(order, seen_ips)
        self.assertEqual(
            flags,
            {
                "mismatch": False,
                "suspicious_email": False,
                "suspicious_phone": False,
                "repeated_ip": False,
            },
        )
        self.assertEqual(seen_ips, {"1.2.3.4"})


if __name__ == "__main__":
    unittest.main()
