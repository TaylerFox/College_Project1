"""Тесты logic/auth.py: хеширование паролей и коды кабинетов."""
from logic.auth import check_password, hash_password, make_join_code


def test_hash_password_format_salt_and_hash():
    stored = hash_password("qwerty")
    salt_hex, hash_hex = stored.split("$")
    assert len(salt_hex) == 32  # 16 байт соли = 32 шестнадцатеричных символа
    assert len(hash_hex) == 64  # SHA-256 = 32 байта = 64 символа


def test_hash_password_does_not_contain_password():
    assert "qwerty" not in hash_password("qwerty")


def test_same_password_gives_different_hashes():
    # Соль случайная, поэтому у двух людей с паролем qwerty хеши разные
    assert hash_password("qwerty") != hash_password("qwerty")


def test_check_password_right_and_wrong():
    stored = hash_password("teach2026")
    assert check_password("teach2026", stored) is True
    assert check_password("teach2027", stored) is False
    assert check_password("", stored) is False


def test_check_password_is_case_sensitive():
    stored = hash_password("Qwerty1")
    assert check_password("qwerty1", stored) is False


def test_check_password_unicode():
    stored = hash_password("пароль2026")
    assert check_password("пароль2026", stored) is True


def test_make_join_code_six_uppercase_hex():
    code = make_join_code()
    assert len(code) == 6
    assert code == code.upper()
    int(code, 16)  # упадёт с ValueError, если там не шестнадцатеричные символы


def test_make_join_code_is_random():
    codes = {make_join_code() for _ in range(50)}
    assert len(codes) > 45  # совпадения возможны, но очень редки
