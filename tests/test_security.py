"""Tests for core/security.py — path traversal, key rotation, input sanitization."""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from core.security import (
    sanitize_file_path,
    sanitize_input,
    validate_content_type,
    validate_session_id,
    APIKeyManager,
)
from core.exceptions import PathTraversalError, ValidationError, AuthenticationError
from pydantic import SecretStr


class TestSanitizeFilePath:
    """Path traversal prevention tests."""

    def test_empty_path_rejected(self):
        with pytest.raises(PathTraversalError, match="Empty"):
            sanitize_file_path("")

    def test_whitespace_only_path_rejected(self):
        with pytest.raises(PathTraversalError):
            sanitize_file_path("   ")

    def test_null_byte_rejected(self):
        with pytest.raises(PathTraversalError, match="Null byte"):
            sanitize_file_path("image.png\0.php")

    def test_control_characters_rejected(self):
        with pytest.raises(PathTraversalError, match="Control character"):
            sanitize_file_path("file\x01.png")

    def test_dot_dot_traversal_rejected(self):
        with pytest.raises(PathTraversalError, match="Path traversal"):
            sanitize_file_path("../../../etc/passwd")

    def test_dot_dot_in_middle_rejected(self):
        with pytest.raises(PathTraversalError, match="Path traversal"):
            sanitize_file_path("uploads/../etc/passwd")

    def test_valid_path_accepted(self, tmp_path):
        base = tmp_path
        test_file = base / "image.png"
        test_file.touch()
        result = sanitize_file_path(str(test_file), base_dir=base)
        assert result == test_file.resolve()

    def test_path_outside_base_rejected(self, tmp_path):
        base = tmp_path / "subdir"
        base.mkdir()
        test_file = tmp_path / "outside.png"
        test_file.touch()
        with pytest.raises(PathTraversalError, match="outside allowed"):
            sanitize_file_path(str(test_file), base_dir=base)


class TestSanitizeInput:
    """Input sanitization tests."""

    def test_null_bytes_removed(self):
        assert sanitize_input("hello\0world") == "helloworld"

    def test_control_characters_removed(self):
        result = sanitize_input("test\x01\x02\x03string")
        assert "\x01" not in result
        assert "test" in result

    def test_whitespace_preserved(self):
        assert sanitize_input("hello world\nline2") == "hello world\nline2"

    def test_truncation(self):
        result = sanitize_input("a" * 200, max_length=10)
        assert len(result) == 10

    def test_empty_input(self):
        assert sanitize_input("") == ""

    def test_none_like_input(self):
        assert sanitize_input(None) == ""


class TestValidateContentType:
    """Content type validation tests."""

    def test_allowed_type(self):
        assert validate_content_type("png", ["png", "jpg"])

    def test_not_allowed_type(self):
        assert not validate_content_type("exe", ["png", "jpg"])

    def test_case_insensitive(self):
        assert validate_content_type("PNG", ["png", "jpg"])

    def test_with_dot_prefix(self):
        assert validate_content_type(".png", [".png", ".jpg"])


class TestValidateSessionId:
    """Session ID validation tests."""

    def test_valid_session_id(self):
        assert validate_session_id("user_123") == "user_123"

    def test_default_for_empty(self):
        assert validate_session_id("") == "default"

    def test_max_length(self):
        with pytest.raises(ValidationError):
            validate_session_id("a" * 65)

    def test_invalid_characters(self):
        with pytest.raises(ValidationError):
            validate_session_id("user@123")

    def test_injection_attempt(self):
        with pytest.raises(ValidationError):
            validate_session_id("user'; DROP TABLE;")


class TestAPIKeyManager:
    """API key rotation tests."""

    def test_initialization_requires_keys(self):
        with pytest.raises(AuthenticationError):
            APIKeyManager([])

    def test_round_robin_rotation(self):
        keys = [SecretStr("key1"), SecretStr("key2"), SecretStr("key3")]
        manager = APIKeyManager(keys)

        first = manager.get_key()
        second = manager.get_key()
        third = manager.get_key()
        fourth = manager.get_key()

        assert first.get_secret_value() != second.get_secret_value()
        assert second.get_secret_value() != third.get_secret_value()
        assert fourth.get_secret_value() == first.get_secret_value()  # wrapped around

    def test_mark_key_failed(self):
        keys = [SecretStr("key1"), SecretStr("key2")]
        manager = APIKeyManager(keys, cooldown_seconds=3600)

        key1 = manager.get_key()
        manager.mark_key_failed(key1)

        # Should only return key2 now
        for _ in range(10):
            assert manager.get_key().get_secret_value() == "key2"

    def test_recover_all(self):
        keys = [SecretStr("key1"), SecretStr("key2")]
        manager = APIKeyManager(keys, cooldown_seconds=3600)

        key1 = manager.get_key()
        manager.mark_key_failed(key1)
        manager.recover_all()

        found_keys = set()
        for _ in range(10):
            found_keys.add(manager.get_key().get_secret_value())
        assert found_keys == {"key1", "key2"}
