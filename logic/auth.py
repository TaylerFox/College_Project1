import hashlib
import hmac
import os
import secrets

ITERATIONS = 600_000


def hash_password(password):
    salt = os.urandom(16)
    password = password.encode("utf-8")
    dk = hashlib.pbkdf2_hmac('sha256', password, salt, ITERATIONS)
    return f"{salt.hex()}${dk.hex()}"


def check_password(password, stored):
    salt_hex, hash_hex = stored.split("$")
    password_bytes = password.encode("utf-8")
    salt = bytes.fromhex(salt_hex)
    expected = bytes.fromhex(hash_hex)
    actual = hashlib.pbkdf2_hmac('sha256', password_bytes, salt, ITERATIONS)
    return hmac.compare_digest(expected, actual)


def make_join_code():
    return secrets.token_hex(3).upper()
